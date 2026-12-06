#!/bin/bash
# One seed of all 3 models. Usage: caffeinate -dis bash run_multi.sh 0
SEED=${1:-0}
for MODEL in blind aware graph; do
  python train_multi.py --model $MODEL --seed $SEED
done
python summarize_multi.py
