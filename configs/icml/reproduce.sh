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
use_hydro() {
  python src/hydro_fetch.py
  if [[ ! -x cache/icml/hydro-env/bin/python ]]; then
    python -m venv cache/icml/hydro-env
  fi
  cache/icml/hydro-env/bin/python -m pip install -r configs/icml/hydro-requirements.txt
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
    python src/foil_reselection.py
    python src/fsi_transfer.py stats
    python src/menu_transfer.py stats
    python src/switch_horizon.py stats
    python src/wake_stats.py
    python src/buoyancy_stats.py
    python src/hydro_stats.py
    python src/flow_figure.py
    python src/selection_rules.py foil report
    python src/selection_rules.py controlled_cylinder report
    python src/forcing_duration.py stats
    python src/forcing_decision_loss.py stats
    python src/selection_response.py
    python src/selection_figure.py
    python src/grid_area.py stats
    python src/long_flow_stats.py
    python src/selection_tables.py foil
    python src/selection_tables.py control
    python src/policy_seed_eval.py stats
    python src/selection_tables.py seeds
    python src/selection_figure.py training
    ;;
  transfer)
    python - <<'PYSETUP'
import json
from pathlib import Path
import sys
sys.path.insert(0,"src")
from wake_fetch import install_asset
root = Path("data/prospective_flow")
for a in json.loads(Path("configs/icml/selection_assets.json").read_text()):
    if a["local"].startswith(("controlled_cylinder/deeponet/", "upstream/")) or a["local"]=="controlled_cylinder/mean_std.pt":
        install_asset(a,root)
PYSETUP
    python src/menu_transfer.py cal
    python src/menu_transfer.py scout
    python src/menu_transfer.py lock
    python src/menu_transfer.py test
    python src/menu_transfer.py stats
    python src/fsi_transfer.py cal
    python src/fsi_transfer.py lock
    python src/fsi_transfer.py test
    python src/fsi_transfer.py stats
    python src/switch_horizon.py lock
    python src/switch_horizon.py test
    python src/switch_horizon.py stats
    python src/transfer_audit.py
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
  prospective)
    if [[ ! -x cache/icml/foil-env/bin/python ]]; then
      python -m venv --system-site-packages cache/icml/foil-env
    fi
    cache/icml/foil-env/bin/python -m pip install --no-deps -r configs/icml/foil-requirements.txt
    output=$(mktemp -d "$OBS_ROOT/cache/prospective-XXXXXXXX")
    mkdir -p "$output/results/icml"
    cp -r configs src "$output/"
    cd "$output"
    for scene in foil controlled_cylinder; do
      python src/selection_data.py fetch "$scene"
      "$OBS_ROOT/cache/icml/foil-env/bin/python" src/selection_forecasts.py "$scene" cal
      python src/selection_rules.py "$scene" lock
      "$OBS_ROOT/cache/icml/foil-env/bin/python" src/selection_forecasts.py "$scene" test
      python src/selection_rules.py "$scene" report
    done
    "$OBS_ROOT/cache/icml/foil-env/bin/python" src/selection_audit.py source
    "$OBS_ROOT/cache/icml/foil-env/bin/python" src/selection_audit.py scores
    "$OBS_ROOT/cache/icml/foil-env/bin/python" src/forcing_duration.py lock
    python src/forcing_duration.py outcomes
    python src/forcing_decision_loss.py lock
    "$OBS_ROOT/cache/icml/foil-env/bin/python" src/forcing_decision_loss.py scout
    python src/forcing_decision_loss.py outcomes
    python src/forcing_decision_loss.py stats
    "$OBS_ROOT/cache/icml/foil-env/bin/python" src/duration_audit.py "$OBS_ROOT" --direct-loss
    "$OBS_ROOT/cache/icml/foil-env/bin/python" src/duration_audit.py "$OBS_ROOT"
    python src/selection_response.py
    cd "$OBS_ROOT"
    python src/selection_verify.py "$output"
    ;;
  grid-area)
    python src/grid_area.py fields
    ;;
  long-flow)
    use_hydro
    cache/icml/hydro-env/bin/python src/long_flow.py --resume
    cache/icml/hydro-env/bin/python src/long_flow.py --replay
    python src/long_flow_stats.py
    ;;
  train-flow-policies)
    use_hydro
    cache/icml/hydro-env/bin/python src/flow_policy_train.py
    cache/icml/hydro-env/bin/python src/policy_seed_eval.py pack
    ;;
  flow-policies)
    use_hydro
    cache/icml/hydro-env/bin/python src/policy_seed_eval.py run
    cache/icml/hydro-env/bin/python src/policy_seed_eval.py replay
    python src/policy_seed_eval.py stats
    python src/selection_tables.py seeds
    python src/selection_figure.py training
    ;;
  hydro)
    use_hydro
    cache/icml/hydro-env/bin/python src/hydro_eval.py
    cache/icml/hydro-env/bin/python src/hydro_audit.py
    python src/hydro_stats.py
    ;;
  *) echo 'Choose quick, simulate, innovation, pendulum, observers, train-observers, train-pendulum, drive, train, flow-stats, transfer, wake, convection, hydro, prospective, grid-area, long-flow, train-flow-policies or flow-policies.' >&2; exit 2 ;;
esac
