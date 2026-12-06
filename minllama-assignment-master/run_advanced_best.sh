#!/usr/bin/env bash
# Reproduce the submitted *-advanced-output.txt files (best configuration per dataset by mean
# dev accuracy over seeds 1, 2, 1337; see results/summary.md). Uses the default seed 1337.
# Needs a GPU (~3 min for SST, ~5 min for CFIMDB on a Kaggle T4). Remove --use_gpu to run on CPU.
set -e

# SST: masked classifier head + LoRA (r=8, alpha=16), lr 5e-4
python run_llama.py --option advanced --adv_method head --lora_rank 8 --lr 5e-4 \
  --epochs 5 --batch_size 80 \
  --train data/sst-train.txt --dev data/sst-dev.txt --test data/sst-test.txt \
  --label-names data/sst-label-mapping.json \
  --dev_out sst-dev-advanced-output.txt --test_out sst-test-advanced-output.txt --use_gpu

# CFIMDB: masked classifier head, full finetuning, lr 2e-5
python run_llama.py --option advanced --adv_method head --lr 2e-5 \
  --epochs 5 --batch_size 10 \
  --train data/cfimdb-train.txt --dev data/cfimdb-dev.txt --test data/cfimdb-test.txt \
  --label-names data/cfimdb-label-mapping.json \
  --dev_out cfimdb-dev-advanced-output.txt --test_out cfimdb-test-advanced-output.txt --use_gpu
