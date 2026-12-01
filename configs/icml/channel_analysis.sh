#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
source env.sh
mkdir -p results/icml cache/tmp
case "${1:-stats}" in
  stats)
    python src/spectrum_audit.py check
    python src/cook_decision.py stats
    python src/acoustic_audit.py stats
    python src/configurable_acoustic.py stats
    python src/spectrum_figure.py
    python src/channel_verification.py --geometry-only
    python src/directional_audit.py check
    python src/three_direction.py check
    python src/imu_audit.py stats
    python src/sensor_transfer.py stats
    python src/packet_stats.py stats
    python src/directional_audit.py stats
    python src/three_direction.py stats
    python src/channel_tail.py stats
    python src/channel_figure.py
    ;;
  acoustic)
    python src/acoustic_audit.py fit
    python src/acoustic_audit.py pilot
    python src/acoustic_audit.py test
    python src/acoustic_audit.py stats
    python src/acoustic_replay.py
    python src/configurable_acoustic.py raw
    python src/configurable_acoustic.py stats
    ;;
  cook)
    if [[ ! -f data/packet_value/cook_inlet/THEOM_DEPLOY.2021-07-02.nc ]]; then
      python src/cook_source.py THEOM.Sig500.20210701.nc.zip THEOM_DEPLOY.2021-07-02.nc
    fi
    python src/cook_decision.py fit
    python src/cook_decision.py scout
    python src/cook_decision.py future
    python src/cook_decision.py stats
    python src/cook_check.py
    python src/rank_three_field.py
    ;;
  optimize)
    if [[ ! -x cache/icml/design-env/bin/python ]]; then
      python -m venv --system-site-packages cache/icml/design-env
      cache/icml/design-env/bin/python -m pip install -r configs/icml/design-requirements.txt
    fi
    cache/icml/design-env/bin/python src/spectrum_audit.py optimize
    cache/icml/design-env/bin/python src/spectrum_audit.py acoustic
    cache/icml/design-env/bin/python src/rank_three_check.py
    python src/spectrum_figure.py
    ;;
  wearables)
    python src/imu_audit.py fit
    python src/imu_audit.py test
    python src/imu_audit.py stats
    python src/sensor_transfer.py fit
    python src/sensor_transfer.py test
    python src/sensor_transfer.py stats
    python src/channel_verification.py
    python src/channel_tail.py raw
    python src/channel_tail.py stats
    ;;
  foil|fsi|convection)
    bash configs/icml/replay_channels.sh "$1"
    ;;
  *) echo 'Choose stats, acoustic, cook, optimize, wearables, foil, fsi or convection.' >&2; exit 2 ;;
esac
