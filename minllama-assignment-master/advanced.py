"""
Advanced extensions on top of the base minllama assignment (used by `--option advanced`).

Everything here is opt-in: the original `prompt` / `finetune` code paths are untouched.

Implemented:
  1. Principled zero-shot prompting
       - causal + key-padding attention mask (inputs are right-padded in a batch)
       - the label distribution is read at the *last real token* of each example
         (the original code reads it at the last position of the batch, often a pad token)
       - prompt without the trailing space (which tokenizes to a stray "▁" token)
       - optional contextual calibration (Zhao et al., 2021, https://arxiv.org/abs/2102.09690)
  2. Masked classification-head finetuning (same head as classifier.py, but with the
     attention mask and pooling at the last real token)
  3. Prompt-based finetuning (Gao et al., 2021 "LM-BFF", https://arxiv.org/abs/2012.15723):
     train the LM head itself to put mass on the label words after the prompt
  4. LoRA (Hu et al., 2021, https://arxiv.org/abs/2106.09685) for parameter-efficient
     finetuning; combinable with 2 and 3.
"""
import copy
import json
import math
import os
import time
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from llama import load_pretrained
from optimizer import AdamW
from tokenizer import Tokenizer


# --------------------------------------------------------------------------------------
# LoRA
# --------------------------------------------------------------------------------------
class LoRALinear(nn.Linear):
    """nn.Linear plus a trainable low-rank update: y = xW^T + (alpha/r) * x A^T B^T.

    Subclasses nn.Linear and re-uses the original `weight` Parameter, so the parameter
    names of the pretrained model (e.g. `layers.0.attention.compute_query.weight`) are kept.
    B is initialised to zero, so at step 0 the model is exactly the pretrained model.
    """

    def __init__(self, base: nn.Linear, r: int, alpha: float, dropout: float):
        super().__init__(base.in_features, base.out_features, bias=base.bias is not None,
                         device=base.weight.device, dtype=base.weight.dtype)
        self.weight = base.weight
        if base.bias is not None:
            self.bias = base.bias
        self.r = r
        self.scaling = alpha / r
        self.lora_A = nn.Parameter(torch.empty(r, base.in_features, device=base.weight.device))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r, device=base.weight.device))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.lora_dropout = nn.Dropout(dropout)

    def forward(self, x):
        out = F.linear(x, self.weight, self.bias)
        lora = F.linear(F.linear(self.lora_dropout(x), self.lora_A), self.lora_B)
        return out + lora * self.scaling


LORA_TARGETS = ("compute_query", "compute_key", "compute_value", "compute_output", "w1", "w2", "w3")


def apply_lora(llama: nn.Module, r: int, alpha: float, dropout: float,
               targets=LORA_TARGETS) -> None:
    """Freeze every Llama parameter and insert LoRA adapters into the target linears."""
    for p in llama.parameters():
        p.requires_grad = False
    for layer in llama.layers:
        for parent in (layer.attention, layer.feed_forward):
            for name in targets:
                if hasattr(parent, name):
                    setattr(parent, name, LoRALinear(getattr(parent, name), r, alpha, dropout))


def count_params(model: nn.Module) -> Tuple[int, int]:
    seen, total, trainable = set(), 0, 0
    for p in model.parameters():
        if id(p) in seen:
            continue
        seen.add(id(p))
        total += p.numel()
        if p.requires_grad:
            trainable += p.numel()
    return trainable, total


# --------------------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------------------
def last_token_states(hidden: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
    """hidden: (bs, seqlen, dim); lengths: (bs,) number of real tokens -> (bs, dim)."""
    idx = (lengths - 1).clamp(min=0)
    return hidden[torch.arange(hidden.shape[0], device=hidden.device), idx]


class PromptClassifier(nn.Module):
    """Scores each label word as the next token after the prompt, using the LM head.

    Used both for zero-shot prompting (frozen) and for prompt-based finetuning.
    forward() returns label logits (bs, num_labels): the LM logits of the label words.
    """

    def __init__(self, pretrained_path: str, label_token_ids: List[int], use_mask: bool = True):
        super().__init__()
        self.llama = load_pretrained(pretrained_path)
        self.register_buffer("label_ids", torch.tensor(label_token_ids, dtype=torch.long), persistent=False)
        self.use_mask = use_mask

    def forward(self, input_ids, attention_mask, lengths):
        _, hidden = self.llama(input_ids, attention_mask=attention_mask if self.use_mask else None)
        h_last = last_token_states(hidden, lengths)
        logits = self.llama.output(h_last)              # (bs, vocab)
        log_probs = F.log_softmax(logits.float(), dim=-1)
        return log_probs[:, self.label_ids]              # log p(label word | x, prompt)


class MaskedHeadClassifier(nn.Module):
    """classifier.LlamaEmbeddingClassifier, but with the attention mask and with pooling
    at the last *real* token instead of the last (possibly padding) position."""

    def __init__(self, pretrained_path: str, num_labels: int, dropout: float, use_mask: bool = True):
        super().__init__()
        self.llama = load_pretrained(pretrained_path)
        self.dropout = nn.Dropout(dropout)
        self.classifier_head = nn.Linear(self.llama.config.dim, num_labels)
        self.use_mask = use_mask

    def forward(self, input_ids, attention_mask, lengths):
        _, hidden = self.llama(input_ids, attention_mask=attention_mask if self.use_mask else None)
        h_last = self.dropout(last_token_states(hidden, lengths))
        return F.log_softmax(self.classifier_head(h_last), dim=-1)


# --------------------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------------------
def read_split(filename: str):
    data = []
    with open(filename, "r", encoding="utf-8") as fp:
        for line in fp:
            label, sent = line.split(" ||| ")
            data.append((sent.strip(), int(label.strip())))
    return data


def make_prompt(label_names: List[str], trailing_space: bool) -> str:
    if len(label_names) == 2:
        label_name_str = " or ".join(label_names)
    else:
        label_name_str = ", ".join(label_names[:-1]) + ", or " + label_names[-1]
    prompt = f"Is this movie {label_name_str}? This movie is"
    return prompt + " " if trailing_space else prompt


class Collator:
    def __init__(self, tokenizer: Tokenizer, prompt: Optional[str]):
        self.tok = tokenizer
        self.prompt = prompt

    def text(self, sent: str) -> str:
        return sent if self.prompt is None else f"{sent} {self.prompt}"

    def __call__(self, batch):
        sents = [s for s, _ in batch]
        labels = torch.tensor([y for _, y in batch], dtype=torch.long)
        enc = [self.tok.encode(self.text(s), bos=True, eos=False) for s in sents]
        lengths = torch.tensor([len(e) for e in enc], dtype=torch.long)
        max_len = int(lengths.max())
        ids = torch.full((len(enc), max_len), self.tok.pad_id, dtype=torch.long)
        mask = torch.zeros((len(enc), max_len), dtype=torch.long)
        for i, e in enumerate(enc):
            ids[i, :len(e)] = torch.tensor(e, dtype=torch.long)
            mask[i, :len(e)] = 1
        return {"input_ids": ids, "attention_mask": mask, "lengths": lengths,
                "labels": labels, "sents": sents}


# --------------------------------------------------------------------------------------
# Train / eval
# --------------------------------------------------------------------------------------
def to_device(batch, device):
    return {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}


@torch.no_grad()
def predict(model, dataloader, device, calibration: Optional[torch.Tensor] = None):
    model.eval()
    preds, golds, sents = [], [], []
    for batch in tqdm(dataloader, desc="eval", leave=False):
        b = to_device(batch, device)
        scores = model(b["input_ids"], b["attention_mask"], b["lengths"])
        if calibration is not None:
            # renormalise over the label set, then divide by the content-free prior
            scores = F.log_softmax(scores, dim=-1) - calibration
        preds.extend(scores.argmax(-1).tolist())
        golds.extend(batch["labels"].tolist())
        sents.extend(batch["sents"])
    acc = float(np.mean(np.array(preds) == np.array(golds)))
    return acc, preds, sents


@torch.no_grad()
def content_free_prior(model, collator, device, inputs=("N/A", "", "[MASK]")):
    """Contextual calibration: average label distribution for content-free inputs."""
    model.eval()
    batch = to_device(collator([(s, 0) for s in inputs]), device)
    scores = model(batch["input_ids"], batch["attention_mask"], batch["lengths"])
    p = F.softmax(scores, dim=-1).mean(0)
    return torch.log(p / p.sum())


def write_predictions(outfile, preds, sents):
    with open(outfile, "w", encoding="utf-8") as f:
        for p, s in zip(preds, sents):
            f.write(f"{p} ||| {s}\n")


def run_advanced(args):
    # Never overwrite the required prompting/finetuning outputs (e.g. when --dev_out is left at
    # its default "cfimdb-dev-prompting-output.txt"): write to <dataset>-*-advanced-output.txt.
    ds_name = os.path.basename(args.train).split("-")[0]
    for split in ("dev", "test"):
        attr = f"{split}_out"
        out = getattr(args, attr)
        if out.endswith("prompting-output.txt") or out.endswith("finetuning-output.txt"):
            new_out = f"{ds_name}-{split}-advanced-output.txt"
            print(f"[advanced] --{attr} {out} is a required output file; writing to {new_out} instead")
            setattr(args, attr, new_out)

    device = torch.device("cuda") if args.use_gpu else torch.device("cpu")
    tokenizer = Tokenizer(args.max_sentence_len)
    label_names = json.load(open(args.label_names, "r"))
    num_labels = len(label_names)
    label_ids = []
    for name in label_names:
        ids = tokenizer.encode(name, bos=False, eos=False)
        assert len(ids) == 1, f"label word {name!r} is not a single token: {ids}"
        label_ids.append(ids[0])

    train_data, dev_data, test_data = read_split(args.train), read_split(args.dev), read_split(args.test)
    method = args.adv_method
    use_mask = not args.no_attention_mask

    if method == "head":
        collator = Collator(tokenizer, prompt=None)
        model = MaskedHeadClassifier(args.pretrained_model_path, num_labels, args.hidden_dropout_prob, use_mask)
    else:  # zeroshot / pft
        prompt = make_prompt(label_names, trailing_space=args.prompt_trailing_space)
        collator = Collator(tokenizer, prompt=prompt)
        model = PromptClassifier(args.pretrained_model_path, label_ids, use_mask)

    if method == "zeroshot":
        for p in model.parameters():
            p.requires_grad = False
    elif args.lora_rank > 0:
        apply_lora(model.llama, args.lora_rank, args.lora_alpha, args.lora_dropout)
    model = model.to(device)
    trainable, total = count_params(model)
    print(f"[advanced] method={method} lora_rank={args.lora_rank} mask={use_mask} "
          f"trainable params={trainable:,} / {total:,} ({100 * trainable / total:.2f}%)")

    dev_loader = DataLoader(dev_data, batch_size=args.batch_size, shuffle=False, collate_fn=collator)
    test_loader = DataLoader(test_data, batch_size=args.batch_size, shuffle=False, collate_fn=collator)

    history = []
    start = time.time()
    if method != "zeroshot":
        train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True, collate_fn=collator)
        optimizer = AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)
        best_dev, best_state = -1.0, None
        for epoch in range(args.epochs):
            model.train()
            total_loss, n = 0.0, 0
            for batch in tqdm(train_loader, desc=f"train-{epoch}"):
                b = to_device(batch, device)
                optimizer.zero_grad()
                scores = model(b["input_ids"], b["attention_mask"], b["lengths"])
                # head: scores are log-probs; pft: label-word logits restricted to the label set
                loss = F.cross_entropy(scores, b["labels"])
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
                n += 1
            dev_acc, _, _ = predict(model, dev_loader, device)
            history.append({"epoch": epoch, "train_loss": total_loss / n, "dev_acc": dev_acc})
            print(f"epoch {epoch}: train loss :: {total_loss / n:.3f}, dev acc :: {dev_acc:.3f}")
            if dev_acc > best_dev:
                best_dev = dev_acc
                best_state = {k: v.detach().to("cpu", copy=True)
                              for k, v in model.state_dict().items()}
        model.load_state_dict(best_state)

    calibration = None
    if args.calibrate:
        calibration = content_free_prior(model, collator, device)
        print(f"[advanced] content-free prior: {calibration.exp().tolist()}")

    dev_acc, dev_pred, dev_sents = predict(model, dev_loader, device, calibration)
    test_acc, test_pred, test_sents = predict(model, test_loader, device, calibration)
    print(f"dev acc :: {dev_acc:.3f}")
    print(f"test acc :: {test_acc:.3f}")
    write_predictions(args.dev_out, dev_pred, dev_sents)
    write_predictions(args.test_out, test_pred, test_sents)

    record = {
        "dataset": os.path.basename(args.train).split("-")[0],
        "method": method, "lora_rank": args.lora_rank, "attention_mask": use_mask,
        "prompt_trailing_space": args.prompt_trailing_space, "calibrate": args.calibrate,
        "seed": args.seed, "lr": args.lr, "epochs": args.epochs, "batch_size": args.batch_size,
        "trainable_params": trainable, "total_params": total,
        "dev_acc": dev_acc, "test_acc": test_acc, "history": history,
        "seconds": round(time.time() - start, 1),
        "dev_out": args.dev_out, "test_out": args.test_out,
    }
    with open(args.results_log, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")
