#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
source env.sh
scene=${1:?Select foil, fsi or convection}
case "$scene" in
  foil|fsi)
    runtime="$OBS_ROOT/cache/icml/foil-env/bin/python"
    if [[ ! -x $runtime ]]; then
      python -m venv --system-site-packages "$OBS_ROOT/cache/icml/foil-env"
      "$runtime" -m pip install --no-deps -r configs/icml/foil-requirements.txt
    fi
    ;;
  convection)
    runtime="$OBS_ROOT/cache/icml/well-env/bin/python"
    if [[ ! -x $runtime ]]; then
      python -m venv --system-site-packages "$OBS_ROOT/cache/icml/well-env"
      "$runtime" -m pip install -r configs/icml/convection-requirements.txt
    fi
    ;;
  *) exit 2 ;;
esac
output=$(mktemp -d "$OBS_ROOT/cache/channel-${scene}-XXXXXXXX")
mkdir -p "$output/results/icml"
cp -r src configs "$output/"
cd "$output"
python src/packet_data.py "$scene" assets
for stage in bank pilot confirm test; do
  python src/packet_data.py "$scene" "$stage"
  "$runtime" src/packet_forecasts.py "$scene" "$stage" --workers "${CHANNEL_WORKERS:-2}" --threads 2
  if [[ $stage == pilot ]]; then
    python src/packet_stats.py lock "$scene"
    python src/three_direction.py lock "$scene"
  fi
done
python - "$OBS_ROOT" "$scene" <<'PY'
from pathlib import Path
import hashlib, json, sys
root,scene=Path(sys.argv[1]),sys.argv[2]
cert={}
for fresh in sorted(Path("results/icml").glob(f"packet_{scene}_*")):
    expected=root/"results/icml"/fresh.name
    key=hashlib.sha256(fresh.read_bytes()).hexdigest()
    if expected.exists() and hashlib.sha256(expected.read_bytes()).hexdigest()!=key:
        raise ValueError(f"Replay disagrees with {fresh.name}")
    cert[fresh.name]=key
Path("replay_manifest.json").write_text(json.dumps(cert,indent=2)+"\n")
print(scene, len(cert), "reconstructed source outputs in",Path.cwd())
PY
