#!/bin/bash
set -eu
source env.sh
for seed in 11 17 23 37 41; do
  for system in burgers reaction; do
    for model in gru context; do
      echo "$system $model $seed"
    done
  done
done | xargs -P 5 -n 3 sh -c 'python src/learn.py "$0" "$1" "$2" >"runs/train-$0-$1-$2.log" 2>&1'
