#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
source env.sh
mkdir -p cache/tmp results/icml results/extension data
use_gymnasium() {
  export PYTHONPATH="$OBS_ROOT/cache/icml/gym${PYTHONPATH:+:$PYTHONPATH}"
  if ! python -c 'import gymnasium as gym; assert gym.__version__ == "1.1.1"' 2>/dev/null; then
    python -m pip install --no-deps --only-binary=:all: --require-hashes --target "$OBS_ROOT/cache/icml/gym" -r "$OBS_ROOT/configs/icml/gym.lock"
  fi
}
case "${1:-quick}" in
  quick)
    bash configs/icml/reproduce.sh flow-stats
    python src/matched_stats.py physical
    python src/matched_stats.py neural
    python src/matched_transfer.py
    python src/icml_figures.py
    python src/matched_audit.py
    python src/matched_aperiodic.py stats
    python src/aperiodic_replay.py
    python src/revision_stats.py --fluid-suite
    python src/pendulum_control.py stats
    python src/pendulum_observers.py stats
    python src/revision_figures.py
    python src/revision_audit.py
    ;;
  innovation)
    for cohort in original fresh; do python src/innovation_control.py "$cohort" --workers 4; done
    python src/innovation_response.py
    python src/revision_stats.py --fluid-suite
    ;;
  pendulum)
    use_gymnasium
    python src/pendulum_control.py run --workers 4
    python src/pendulum_native_replay.py
    python src/pendulum_control.py stats
    ;;
  observers)
    use_gymnasium
    python src/pendulum_observers.py run --workers 4
    python src/pendulum_observers.py stats
    python src/pendulum_observers.py audit
    ;;
  train-observers)
    use_gymnasium
    run_dir=$(mktemp -d "$OBS_ROOT/cache/observer-fit-XXXXXXXX")
    mkdir -p "$run_dir/data"
    cd "$run_dir"
    python "$OBS_ROOT/src/pendulum_model.py" build
    python "$OBS_ROOT/src/pendulum_observers.py" train --workers 5
    echo "$run_dir/runs/icml/pendulum_observers"
    ;;
  train-pendulum)
    use_gymnasium
    run_dir=$(mktemp -d "$OBS_ROOT/cache/pendulum-fit-XXXXXXXX")
    mkdir -p "$run_dir/data"
    cd "$run_dir"
    python "$OBS_ROOT/src/pendulum_model.py" build
    python "$OBS_ROOT/src/pendulum_model.py" train
    echo "$run_dir/runs/icml/pendulum"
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
  flow-stats)
    python src/wake_stats.py
    python src/buoyancy_stats.py
    python src/hydro_stats.py
    python src/flow_figure.py
    ;;
  wake)
    python src/wake_fetch.py
    python src/wake_eval.py
    python src/wake_stats.py
    python src/wake_audit.py
    ;;
  convection)
    python src/buoyancy_fetch.py
    if [[ ! -x cache/icml/well-env/bin/python ]]; then
      python -m venv --system-site-packages cache/icml/well-env
    fi
    cache/icml/well-env/bin/python -m pip install -r configs/icml/convection-requirements.txt
    cache/icml/well-env/bin/python src/buoyancy_eval.py --workers 3 --threads 2
    cache/icml/well-env/bin/python src/buoyancy_audit.py
    python src/buoyancy_stats.py
    ;;
  hydro)
    python src/hydro_fetch.py
    if [[ ! -x cache/icml/hydro-env/bin/python ]]; then
      python -m venv cache/icml/hydro-env
    fi
    cache/icml/hydro-env/bin/python -m pip install -r configs/icml/hydro-requirements.txt
    cache/icml/hydro-env/bin/python src/hydro_eval.py
    cache/icml/hydro-env/bin/python src/hydro_audit.py
    python src/hydro_stats.py
    ;;
  *) echo 'Choose quick, simulate, innovation, pendulum, observers, train-observers, train-pendulum, drive, train, flow-stats, wake, convection or hydro.' >&2; exit 2 ;;
esac
