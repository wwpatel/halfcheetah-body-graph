#!/bin/bash
# Runs all 4 variants for one seed. Change SEED to 1, 2 for more seeds.
SEED=${1:-0}
for MODEL in mlp graph; do
  for C in 0 1; do
    python train_ant.py --model $MODEL --contact $C --seed $SEED
  done
done
python summarize.py
