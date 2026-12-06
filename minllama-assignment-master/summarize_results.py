"""Summarise results/*.jsonl into a markdown summary and LaTeX tables for the report,
and copy the best advanced configuration's (seed 1337) predictions to
<dataset>-{dev,test}-advanced-output.txt.

Usage: python summarize_results.py [report_tables_dir]
"""
import json
import os
import re
import shutil
import sys
from collections import defaultdict

import numpy as np

TABLE_DIR = sys.argv[1] if len(sys.argv) > 1 else os.path.join("..", "report", "tables")
DATASETS = ("sst", "cfimdb")

ZS_ROWS = [
    ("majority", "\\textit{Luôn đoán lớp phổ biến nhất (tập train)}"),
    ("prompt", "Zero-shot gốc (\\texttt{--option prompt})"),
    ("zs1", "+ đọc dự đoán tại token thật cuối cùng"),
    ("zs2", "+ causal mask \\& padding mask"),
    ("zs3", "+ bỏ dấu cách thừa cuối prompt"),
    ("zs4", "+ contextual calibration"),
]
FT_ROWS = [
    ("baseline", "Finetune gốc (\\texttt{classifier.py})"),
    ("head", "Classifier head + attention mask"),
    ("pft", "Prompt-based finetuning (PFT)"),
    ("head-lora", "Head + mask + LoRA ($r{=}8$)"),
    ("pft-lora", "PFT + LoRA ($r{=}8$)"),
]


def tag_of(rec):
    if "dev_out" not in rec and rec["method"] == "zeroshot":
        # older records without output paths: derive the zero-shot ablation tag from the flags
        if not rec["attention_mask"]:
            tag = "zs1"
        elif rec["prompt_trailing_space"]:
            tag = "zs2"
        else:
            tag = "zs4" if rec["calibrate"] else "zs3"
        rec["dev_out"] = f"results/outputs/{rec['dataset']}-dev-{tag}.txt"
        rec["test_out"] = f"results/outputs/{rec['dataset']}-test-{tag}.txt"
    name = os.path.basename(rec["dev_out"])
    m = re.match(r"(sst|cfimdb)-dev-(.+?)(?:-s\d+)?\.txt$", name)
    return m.group(2)


def load(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def file_acc(pred_file, gold_file):
    if not (os.path.exists(pred_file) and os.path.exists(gold_file)):
        return None
    preds = [int(l.split(" ||| ")[0]) for l in open(pred_file, encoding="utf-8")]
    golds = [int(l.split(" ||| ")[0]) for l in open(gold_file, encoding="utf-8")]
    return float(np.mean(np.array(preds) == np.array(golds)))


def main():
    recs = load("results/zeroshot.jsonl") + load("results/finetune.jsonl")
    groups = defaultdict(list)  # (dataset, tag) -> records (last one per seed wins)
    for r in recs:
        groups[(r["dataset"], tag_of(r))].append(r)
    for k, v in groups.items():
        by_seed = {r["seed"]: r for r in v}
        groups[k] = list(by_seed.values())

    # original zero-shot prompting outputs (from --option prompt)
    for ds in DATASETS:
        dev = file_acc(f"{ds}-dev-prompting-output.txt", f"data/{ds}-dev.txt")
        test = file_acc(f"{ds}-test-prompting-output.txt", f"data/{ds}-test.txt")
        if dev is not None:
            groups[(ds, "prompt")] = [{"seed": 1337, "dev_acc": dev, "test_acc": test,
                                       "trainable_params": 0, "seconds": None}]

    # baseline finetune not re-run (SKIP_BASELINE=1): use the submitted *-finetuning-output.txt
    for ds in DATASETS:
        if (ds, "baseline") not in groups:
            dev = file_acc(f"{ds}-dev-finetuning-output.txt", f"data/{ds}-dev.txt")
            test = file_acc(f"{ds}-test-finetuning-output.txt", f"data/{ds}-test.txt")
            if dev is not None:
                groups[(ds, "baseline")] = [{"seed": 1337, "dev_acc": dev, "test_acc": test,
                                             "trainable_params": None, "seconds": None}]

    # reference point: always predict the most frequent training label
    for ds in DATASETS:
        if not os.path.exists(f"data/{ds}-train.txt"):
            continue
        train = [int(l.split(" ||| ")[0]) for l in open(f"data/{ds}-train.txt", encoding="utf-8")]
        major = max(set(train), key=train.count)
        accs = {}
        for split in ("dev", "test"):
            gold = [int(l.split(" ||| ")[0]) for l in open(f"data/{ds}-{split}.txt", encoding="utf-8")]
            accs[split] = float(np.mean(np.array(gold) == major))
        groups[(ds, "majority")] = [{"seed": 0, "dev_acc": accs["dev"], "test_acc": accs["test"],
                                     "trainable_params": 0, "seconds": None}]

    def stat(ds, tag, key):
        v = [r[key] for r in groups.get((ds, tag), []) if r.get(key) is not None]
        if not v:
            return None
        return float(np.mean(v)), float(np.std(v)), len(v)

    PENDING = "\\pending{?}"

    def fmt(s, best=False):
        if s is None:
            return PENDING
        mean, std, n = s
        txt = f"{mean:.3f}" if n == 1 else f"{mean:.3f} $\\pm$ {std:.3f}"
        return f"\\textbf{{{txt}}}" if best else txt

    os.makedirs(TABLE_DIR, exist_ok=True)
    md = ["| dataset | config | n seeds | dev acc | test acc | trainable params | sec/run |", "|---|---|---|---|---|---|---|"]
    for (ds, tag), v in sorted(groups.items()):
        d, t = stat(ds, tag, "dev_acc"), stat(ds, tag, "test_acc")
        tp = v[0].get("trainable_params")
        secs = [r["seconds"] for r in v if r.get("seconds")]
        test_txt = f"{t[0]:.3f} ± {t[1]:.3f}" if t and ds == "sst" else "-"
        secs_txt = f"{np.mean(secs):.0f}" if secs else "-"
        md.append(f"| {ds} | {tag} | {len(v)} | {d[0]:.3f} ± {d[1]:.3f} | {test_txt} | "
                  f"{tp if tp is not None else '-'} | {secs_txt} |")
    os.makedirs("results", exist_ok=True)
    open("results/summary.md", "w", encoding="utf-8").write("\n".join(md) + "\n")
    print("\n".join(md))

    def write_table(rows, fname, with_params):
        have = rows  # always write every row; missing values are marked as pending
        best = {}
        for ds in DATASETS:
            means = {t: stat(ds, t, "dev_acc")[0] for t, _ in have
                     if t != "majority" and stat(ds, t, "dev_acc")}
            best[ds] = max(means, key=means.get) if means else None
        lines = []
        for tag, name in have:
            cells = [name]
            if with_params:
                tp = next((r.get("trainable_params") for ds in DATASETS
                           for r in groups.get((ds, tag), []) if r.get("trainable_params")), None)
                if tag == "baseline":
                    tp = next((r.get("trainable_params") for ds in DATASETS
                               for r in groups.get((ds, "head"), []) if r.get("trainable_params")), None)
                cells.append(f"{tp / 1e6:.2f}M" if tp else PENDING)
            cells += [fmt(stat("sst", tag, "dev_acc"), best["sst"] == tag),
                      fmt(stat("sst", tag, "test_acc")),
                      fmt(stat("cfimdb", tag, "dev_acc"), best["cfimdb"] == tag)]
            lines.append(" & ".join(cells) + " \\\\" + (" \\midrule" if tag == "majority" else ""))
        open(os.path.join(TABLE_DIR, fname), "w", encoding="utf-8").write("\n".join(lines) + "\n")
        print(f"wrote {os.path.join(TABLE_DIR, fname)}")

    write_table(ZS_ROWS, "zeroshot_rows.tex", with_params=False)
    write_table(FT_ROWS, "finetune_rows.tex", with_params=True)

    # convergence: mean dev accuracy after the first epoch, and the epoch with the best dev acc
    lines = []
    for tag, name in FT_ROWS:
        cells = [name]
        for ds in DATASETS:
            runs = [r for r in groups.get((ds, tag), []) if r.get("history")]
            if runs:
                e1 = np.mean([r["history"][0]["dev_acc"] for r in runs])
                best_ep = sorted(1 + max(range(len(r["history"])), key=lambda i: r["history"][i]["dev_acc"])
                                 for r in runs)
                cells += [f"{e1:.3f}", ", ".join(map(str, best_ep))]
            else:
                cells += [PENDING, PENDING]
        lines.append(" & ".join(cells) + " \\\\")
    open(os.path.join(TABLE_DIR, "epoch1_rows.tex"), "w", encoding="utf-8").write("\n".join(lines) + "\n")

    # seeds used for the finetuning table
    seeds = sorted({r["seed"] for r in load("results/finetune.jsonl")})
    open(os.path.join(TABLE_DIR, "seeds.tex"), "w", encoding="utf-8").write(
        (", ".join(map(str, seeds)) if seeds else PENDING) + "\n")

    # required-part finetuning row: accuracy of the submitted *-finetuning-output.txt files
    def sub_val(ds, split):
        a = file_acc(f"{ds}-{split}-finetuning-output.txt", f"data/{ds}-{split}.txt")
        return f"{a:.3f}" if a is not None else PENDING
    open(os.path.join(TABLE_DIR, "required_finetune.tex"), "w", encoding="utf-8").write(
        f"{sub_val('sst', 'dev')} / {sub_val('sst', 'test')} & 0.414 / 0.418 & "
        f"{sub_val('cfimdb', 'dev')} & 0.800\n")

    # copy predictions of the best advanced configuration to the *-advanced-output.txt files
    adv_tags = [t for t, _ in FT_ROWS if t != "baseline"] + [t for t, _ in ZS_ROWS if t != "prompt"]
    for ds in DATASETS:
        cands = {t: stat(ds, t, "dev_acc")[0] for t in adv_tags if stat(ds, t, "dev_acc")}
        if not cands:
            continue
        best_tag = max(cands, key=cands.get)
        runs = groups[(ds, best_tag)]
        run = next((r for r in runs if r["seed"] == 1337), runs[0])
        shutil.copy(run["dev_out"], f"{ds}-dev-advanced-output.txt")
        shutil.copy(run["test_out"], f"{ds}-test-advanced-output.txt")
        print(f"{ds}: best advanced config = {best_tag} (mean dev {cands[best_tag]:.3f}); "
              f"copied seed {run['seed']} predictions to {ds}-*-advanced-output.txt")
        open(os.path.join(TABLE_DIR, f"best_{ds}.tex"), "w").write(best_tag + "\n")


if __name__ == "__main__":
    main()
