set -eu
source equilibrium/env.sh
python equilibrium/tests/panel.py > equilibrium/runs/panel.log 2>&1
python equilibrium/tests/replay.py > equilibrium/runs/replay.log 2>&1
python equilibrium/tests/refine.py > equilibrium/runs/refine.log 2>&1
python equilibrium/tests/failure.py > equilibrium/runs/failure.log 2>&1
python equilibrium/risk/prepare.py equilibrium/results/mesh_constants.json
python equilibrium/tests/profile_solver.py > equilibrium/runs/profile.log 2>&1
