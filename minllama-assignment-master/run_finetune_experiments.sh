#!/usr/bin/env bash
# Finetuning experiments (needs a GPU, e.g. Kaggle T4). ~2h on a T4 for everything.
# Usage:  bash run_finetune_experiments.sh            (all seeds)
#         SEEDS="1337" bash run_finetune_experiments.sh   (quick, one seed)
# Seed 1337 (the default) runs last, so the required *-finetuning-output.txt files
# come from the default command.
set -e
SEEDS=${SEEDS:-"1 2 1337"}
GPU=${GPU:---use_gpu}
LORA_LR=${LORA_LR:-5e-4}
mkdir -p results/outputs results/logs

for ds in sst cfimdb; do
  if [ $ds = sst ]; then BS=80; else BS=10; fi
  DATA="--train data/$ds-train.txt --dev data/$ds-dev.txt --test data/$ds-test.txt --label-names data/$ds-label-mapping.json"
  for seed in $SEEDS; do
    O=results/outputs/$ds
    L=results/logs/$ds

    # B0: the original finetuning command (classifier.py), unchanged
    t0=$(date +%s)
    python run_llama.py --option finetune --epochs 5 --lr 2e-5 --batch_size $BS $DATA \
      --dev_out $ds-dev-finetuning-output.txt --test_out $ds-test-finetuning-output.txt \
      --seed $seed $GPU > $L-baseline-s$seed.log 2>&1
    rm -f finetune-5-2e-05.pt
    cp $ds-dev-finetuning-output.txt $O-dev-baseline-s$seed.txt
    cp $ds-test-finetuning-output.txt $O-test-baseline-s$seed.txt
    python - "$ds" "$seed" "$BS" "$L-baseline-s$seed.log" "$(( $(date +%s) - t0 ))" <<'PY'
import json, re, sys
ds, seed, bs, log, secs = sys.argv[1:]
txt = open(log, encoding="utf-8", errors="ignore").read()
dev = [float(x) for x in re.findall(r"^dev acc :: ([0-9.]+)", txt, re.M)][-1]
test = [float(x) for x in re.findall(r"^test acc :: ([0-9.]+)", txt, re.M)][-1]
hist = [float(x) for x in re.findall(r"epoch \d+: .*dev acc :: ([0-9.]+)", txt)]
rec = dict(dataset=ds, method="baseline", lora_rank=0, attention_mask=False, calibrate=False,
           prompt_trailing_space=False, seed=int(seed), lr=2e-5, epochs=5, batch_size=int(bs),
           trainable_params=None, dev_acc=dev, test_acc=test,
           history=[{"epoch": i, "dev_acc": a} for i, a in enumerate(hist)], seconds=float(secs),
           dev_out=f"results/outputs/{ds}-dev-baseline-s{seed}.txt",
           test_out=f"results/outputs/{ds}-test-baseline-s{seed}.txt")
open("results/finetune.jsonl", "a").write(json.dumps(rec) + "\n")
print(ds, "baseline seed", seed, "dev", dev)
PY

    run_adv () {  # $1 = tag, rest = extra args
      tag=$1; shift
      python run_llama.py --option advanced --epochs 5 --batch_size $BS $DATA --seed $seed $GPU \
        --dev_out $O-dev-$tag-s$seed.txt --test_out $O-test-$tag-s$seed.txt \
        --results_log results/finetune.jsonl "$@" > $L-$tag-s$seed.log 2>&1
      echo "$ds $tag seed $seed: $(grep '^dev acc' $L-$tag-s$seed.log)"
    }
    run_adv head      --adv_method head --lr 2e-5
    run_adv pft       --adv_method pft  --lr 2e-5
    run_adv head-lora --adv_method head --lora_rank 8 --lr $LORA_LR
    run_adv pft-lora  --adv_method pft  --lora_rank 8 --lr $LORA_LR
  done
done
python summarize_results.py
