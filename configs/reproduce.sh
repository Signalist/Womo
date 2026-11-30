#!/bin/bash
# Execute inside a fresh local export. Existing experiment files stay protected.
set -euo pipefail
if [[ -e data/burgers_train.npz || -e runs/burgers_gru_11 ]]; then
  echo 'Training outputs already present. Use the README clean-export command or the individual analysis entry points.' >&2
  exit 1
fi
mkdir -p runs data cache/tmp
source env.sh
for split in train val pilot test confirm;do python src/world.py "$split";done
python src/observer.py
python src/coda.py
python src/select.py
python src/checks.py
python src/causality.py
bash configs/train.sh
for system in burgers reaction;do
  for seed in 11 17 23 37 41;do echo "$system $seed";done
done | xargs -n 2 -P 5 sh -c 'python src/learn.py "$0" hip "$1"'
for split in pilot test confirm;do python src/batch.py "$split";done
python src/control.py
python src/diagnose.py
python src/stress.py
python src/toy.py
python src/branches.py
python src/branch_stats.py
python src/swap.py
python src/reaction_shift.py
python src/extra.py
for system in burgers reaction;do
  for seed in 11 17 23 37 41;do echo "$system $seed";done
done | xargs -n 2 -P 5 sh -c 'python src/partial_train.py "$0" "$1"'
python src/partial_eval.py
python src/recovery.py
python src/stats.py
python src/real_fetch.py
python src/real.py
python src/figures.py
python src/manifest.py
python src/learned_summary.py
