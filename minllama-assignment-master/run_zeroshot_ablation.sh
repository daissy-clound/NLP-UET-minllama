#!/usr/bin/env bash
# Zero-shot ablation (no training; runs on CPU in a few minutes). Add --use_gpu if available.
# Each row adds one fix on top of the previous one.
set -e
GPU=${GPU:-}
for ds in sst cfimdb; do
  COMMON="--option advanced --adv_method zeroshot --batch_size 10 --train data/$ds-train.txt --dev data/$ds-dev.txt --test data/$ds-test.txt --label-names data/$ds-label-mapping.json --results_log results/zeroshot.jsonl $GPU"
  # Z1: read the prediction at the last real token, but still no mask and original prompt
  python run_llama.py $COMMON --no_attention_mask --prompt_trailing_space --dev_out results/outputs/$ds-dev-zs1.txt --test_out results/outputs/$ds-test-zs1.txt
  # Z2: + causal & padding attention mask
  python run_llama.py $COMMON --prompt_trailing_space --dev_out results/outputs/$ds-dev-zs2.txt --test_out results/outputs/$ds-test-zs2.txt
  # Z3: + prompt without the trailing space
  python run_llama.py $COMMON --dev_out results/outputs/$ds-dev-zs3.txt --test_out results/outputs/$ds-test-zs3.txt
  # Z4: + contextual calibration
  python run_llama.py $COMMON --calibrate --dev_out results/outputs/$ds-dev-zs4.txt --test_out results/outputs/$ds-test-zs4.txt
done
