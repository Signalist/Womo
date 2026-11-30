#!/usr/bin/env bash
# Run inside the project or a fresh export, with the Python environment in configs/environment.lock.
set -euo pipefail
cd "$(dirname "$0")/../.."
source env.sh
mkdir -p cache/tmp results/extension
mode=${1:-quick}
case "$mode" in
  full)
    if [[ -d runs/extension/long || -e data/long_burgers_train.npz ]]; then
      echo 'Use full in a fresh export. This directory already has training outputs.' >&2
      exit 1
    fi
    mkdir -p data runs/extension
    python src/battery_fetch.py
    for cohort in dev room hot signed; do python src/battery_events.py "$cohort"; done
    for cohort in dev room hot; do python src/battery_eval.py "$cohort"; done
    for cohort in room hot; do python src/battery_history.py "$cohort"; done
    python src/battery_clock.py
    python src/load_transfer.py
    for split in pilot test confirm; do python src/feedback.py "$split"; done
    python src/feedback_mechanism.py
    python src/action_replay.py
    python src/action_grid.py
    python src/action_replay.py --grid
    python src/long_model.py build
    python src/long_model.py train
    python src/long_model.py test_data
    python src/long_eval.py
    python src/extension_release.py
    ;;
  paper)
    mkdir -p cache/tex
    export SOURCE_DATE_EPOCH=1795996800
    for pass in 1 2; do
      pdflatex -interaction=nonstopmode -halt-on-error -output-directory=cache/tex paper/observation_timing.tex >cache/tex/build.log
    done
    cp cache/tex/observation_timing.pdf paper/observation_timing.pdf
    exit 0
    ;;
  quick) ;;
  *) echo 'Expected quick, full or paper' >&2; exit 2 ;;
esac
python src/extension_stats.py all
python src/extension_figures.py
if [[ "$mode" == "full" ]]; then
  python src/extension_verify.py --new-timings
else
  python src/extension_verify.py
fi

