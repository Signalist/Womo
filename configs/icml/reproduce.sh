#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
source env.sh
mkdir -p cache/tmp results/icml results/extension data
case "${1:-quick}" in
  quick)
    python src/matched_stats.py physical
    python src/matched_stats.py neural
    python src/matched_transfer.py
    python src/icml_figures.py
    python src/matched_audit.py
    python src/matched_aperiodic.py stats
    python src/aperiodic_replay.py
    python src/wuppertal_score.py
    ;;
  simulate)
    for split in fd spectral; do
      python src/matched_control.py "$split" --workers 4
      python src/matched_neural_control.py "$split" --workers 4
    done
    ;;
  drive)
    python src/matched_aperiodic.py run --workers 4
    python src/matched_aperiodic.py stats
    python src/aperiodic_replay.py
    ;;
  train)
    # Preserve the supplied fits. This rerun uses a separate working directory.
    run_dir=$(mktemp -d "$OBS_ROOT/cache/fit-XXXXXXXX")
    mkdir -p "$run_dir/data"
    cd "$run_dir"
    python "$OBS_ROOT/src/matched_learning.py" build --workers 4
    python "$OBS_ROOT/src/matched_learning.py" train --workers 4
    echo "$run_dir/runs/icml/learned"
    ;;
  external)
    python src/wuppertal_fetch.py
    7z x -y -odata/wuppertal/dev data/wuppertal/Batch1.7z '*.csv' -r
    7z x -y -odata/wuppertal/test data/wuppertal/Batch19Batch50.7z '*.csv' -r
    python src/wuppertal_events.py dev
    python src/wuppertal_events.py test
    python src/wuppertal_audit.py
    python src/wuppertal_score.py
    ;;
  nasa)
    python src/battery_fetch.py
    for split in dev room hot signed; do python src/battery_events.py "$split"; done
    for split in dev room hot; do python src/battery_eval.py "$split"; done
    python src/battery_clock.py
    ;;
  *) echo 'Choose quick, simulate, drive, train, external or nasa.' >&2; exit 2 ;;
esac
