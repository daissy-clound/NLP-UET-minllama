"""Offline analysis of per-class bias tuning and soft-vote ensembles (no GPU needed).

Reads the label log-probabilities written by
    python run_llama.py --option advanced ... --save_scores results/scores/sst-<tag>-s<seed>
(see run_class_bias_experiments.sh) and reports, on SST test:
  * each run before / after a per-class bias tuned on dev (advanced.tune_class_bias),
  * soft-vote ensembles (mean of probabilities over seeds, optionally over configs),
    before / after bias tuning on the ensemble's own dev probabilities.
The bias and every ensemble choice use dev only; test is evaluated once per row.

Usage:  python analyze_class_bias.py [--dataset sst] [--objective macro_f1]
Writes results/class_bias_summary.md.
"""
import argparse
import glob
import os
import re
from collections import defaultdict

import numpy as np

from advanced import macro_f1, tune_class_bias

LABELS = {"sst": ["v.neg", "neg", "neu", "pos", "v.pos"], "cfimdb": ["neg", "pos"]}


def gold(dataset, split):
    with open(f"data/{dataset}-{split}.txt", encoding="utf-8") as f:
        return np.array([int(line.split("|||")[0]) for line in f])


def metrics(scores, golds, bias):
    preds = (scores + bias).argmax(-1)
    k = scores.shape[1]
    recall = [float(np.mean(preds[golds == c] == c)) for c in range(k)]
    share = [float(np.mean(preds == c)) for c in range(k)]
    return float(np.mean(preds == golds)), macro_f1(preds, golds, k), recall, share


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="sst")
    ap.add_argument("--objective", default="macro_f1", choices=("macro_f1", "accuracy"))
    ap.add_argument("--scores_dir", default="results/scores")
    ap.add_argument("--out", default="results/class_bias_summary.md")
    args = ap.parse_args()

    g_dev, g_test = gold(args.dataset, "dev"), gold(args.dataset, "test")
    runs = defaultdict(dict)  # tag -> seed -> (dev, test)
    for f in sorted(glob.glob(os.path.join(args.scores_dir, f"{args.dataset}-*-s*-dev.npy"))):
        m = re.match(rf"{args.dataset}-(.+)-s(\d+)-dev\.npy$", os.path.basename(f))
        tag, seed = m.group(1), int(m.group(2))
        runs[tag][seed] = (np.load(f), np.load(f.replace("-dev.npy", "-test.npy")))
    if not runs:
        raise SystemExit(f"no score files in {args.scores_dir}; run run_class_bias_experiments.sh first")

    labels = LABELS.get(args.dataset, [str(i) for i in range(len(next(iter(runs.values()))))])
    header = ("| Model | Bias | Test acc | Test macro-F1 | " + " | ".join(f"R {l}" for l in labels)
              + f" | Pred. share {labels[-1]} |")
    rows = [header, "|" + "---|" * (header.count("|") - 1)]

    def add_row(name, dev, test):
        for use_bias in (False, True):
            bias = tune_class_bias(dev, g_dev, args.objective) if use_bias else np.zeros(dev.shape[1])
            acc, f1, rec, share = metrics(test, g_test, bias)
            rows.append(f"| {name} | {'tuned' if use_bias else '-'} | {acc:.3f} | {f1:.3f} | "
                        + " | ".join(f"{r:.3f}" for r in rec) + f" | {share[-1]:.3f} |")
        return bias

    biases = {}
    for tag in sorted(runs):
        for seed in sorted(runs[tag]):
            dev, test = runs[tag][seed]
            biases[f"{tag}-s{seed}"] = add_row(f"{tag} s{seed}", dev, test)

    # Soft-vote ensembles: average probabilities (not log-probs) over members.
    def soft(members):
        dev = np.log(np.mean([np.exp(d) for d, _ in members], axis=0))
        test = np.log(np.mean([np.exp(t) for _, t in members], axis=0))
        return dev, test

    for tag in sorted(runs):
        if len(runs[tag]) > 1:
            add_row(f"ensemble {tag} x{len(runs[tag])}", *soft(list(runs[tag].values())))
    if len(runs) > 1:
        allm = [v for tag in sorted(runs) for v in runs[tag].values()]
        add_row(f"ensemble all ({'+'.join(sorted(runs))}) x{len(allm)}", *soft(allm))

    gold_share = float(np.mean(g_test == len(labels) - 1))
    text = "\n".join([
        f"# Per-class bias tuning ({args.dataset}, objective = {args.objective})",
        "",
        "Bias tuned on dev only, then applied to test. R = per-class recall on test.",
        f"True share of '{labels[-1]}' in test: {gold_share:.3f}.",
        "",
        *rows,
        "",
        "Tuned biases (added to label log-probs, class 0 fixed at 0):",
        "",
        *[f"- {k}: {np.round(b, 2).tolist()}" for k, b in biases.items()],
        "",
    ])
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(text)
    print(text)


if __name__ == "__main__":
    main()
