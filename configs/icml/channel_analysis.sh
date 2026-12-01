#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
source env.sh
mkdir -p results/icml cache/tmp
case "${1:-stats}" in
  stats)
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
  *) echo 'Choose stats, wearables, foil, fsi or convection.' >&2; exit 2 ;;
esac
