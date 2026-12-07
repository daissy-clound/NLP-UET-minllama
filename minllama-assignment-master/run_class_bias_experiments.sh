#!/usr/bin/env bash
# Per-class bias tuning experiments on SST (needs a GPU, e.g. Kaggle T4).
# Each run retrains with the same seeds/hyperparameters as run_finetune_experiments.sh, saves the
# dev/test label log-probabilities, and writes bias-tuned predictions (bias tuned on dev only).
# ~3.5 min per run on a T4: default 3 configs x 3 seeds ~ 35 min.
# Usage:  bash run_class_bias_experiments.sh
#         CONFIGS="head-lora" bash run_class_bias_experiments.sh      (only the submitted config, ~11 min)
#         SEEDS="1337" CONFIGS="head-lora" bash run_class_bias_experiments.sh   (~4 min)
# Then (CPU is fine):  python analyze_class_bias.py
# The submitted *-output.txt files are never touched.
set -e
SEEDS=${SEEDS:-"1 2 1337"}
CONFIGS=${CONFIGS:-"head-lora pft-lora pft"}
GPU=${GPU:---use_gpu}
OBJ=${OBJ:-macro_f1}
mkdir -p results/outputs results/logs results/scores

ds=sst
DATA="--train data/$ds-train.txt --dev data/$ds-dev.txt --test data/$ds-test.txt --label-names data/$ds-label-mapping.json"
for seed in $SEEDS; do
  for tag in $CONFIGS; do
    case $tag in
      head-lora) ARGS="--adv_method head --lora_rank 8 --lr 5e-4" ;;
      pft-lora)  ARGS="--adv_method pft --lora_rank 8 --lr 5e-4" ;;
      pft)       ARGS="--adv_method pft --lr 2e-5" ;;
      head)      ARGS="--adv_method head --lr 2e-5" ;;
      *) echo "unknown config $tag"; exit 1 ;;
    esac
    python run_llama.py --option advanced --epochs 5 --batch_size 80 $DATA --seed $seed $GPU $ARGS \
      --tune_class_bias $OBJ --save_scores results/scores/$ds-$tag-s$seed \
      --dev_out results/outputs/$ds-dev-$tag-bias-s$seed.txt \
      --test_out results/outputs/$ds-test-$tag-bias-s$seed.txt \
      --results_log results/class_bias.jsonl > results/logs/$ds-$tag-bias-s$seed.log 2>&1
    echo "$ds $tag seed $seed: $(grep -E '^\[advanced\] (class bias|before bias)|^test acc' results/logs/$ds-$tag-bias-s$seed.log | tr '\n' ' ')"
  done
done
python analyze_class_bias.py --dataset $ds --objective $OBJ
