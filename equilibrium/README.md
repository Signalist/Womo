# Reproducing the finite-catalogue study

## Current pressure-certification manuscript

Build from the repository root with the checked-in ICML style:

```bash
source env.sh
bash equilibrium/submission/build.sh
python equilibrium/submission/check_evidence.py
```

The numerical audit reconstructs exact online costs, the relative cost of the lower-information controls, independently assembled four-bank pressure labels, and one-profile calibration costs from the tracked result tables. It uses the Python standard library and requires no data download. Compare its output with [the frozen audit](submission/evidence.json). The manuscript's last appendix lists the scripts and pinned inputs needed to generate the numerical results, rather than only aggregate them. SPE10 and the geologic conductivity rasters are read from the public source archives. The [focused PDF](submission/manuscript.pdf) carries the direct proofs and experiments. The 101-page pre-edit artifact is recoverable from commit `552fc8e` in the same repository; other historical experiments are documented below.

## Earlier finite-catalogue study

Run all commands from the womo-inverse repository root. The archived four-candidate initial-design study remains at the repository root. This directory contains the subsequent independent study.

    source equilibrium/env.sh
    python equilibrium/tests/sharp.py
    python equilibrium/tests/certify.py
    python equilibrium/tests/linear.py

The project environment is Python 3.12 with NumPy 1.26.4, SciPy 1.15.3, scikit-fem 11.0.0 and Matplotlib 3.10.3. The complete original environment is listed in ../data/manifests/environment.json. A clean virtual environment with these packages suffices for the mechanics; verify its interpreter precedes system Python. Budgets and seed splits are recorded in configs. Use one allocated CPU worker and one numeric thread. No weights, closed external data, scheduler access or GPU jobs are required.

    python equilibrium/tests/holdout.py --start 0 --end 128
    python equilibrium/tests/analyze.py
    python equilibrium/tests/plot.py
    bash equilibrium/tests/followups.sh

The holdout entry point resumes tickets that lack a JSON completion record, and exposes --start and --end for explicit subsets. Every completed ticket has a JSON trace and a compressed NPZ containing graded checkpoint densities, reference designs and *all* independent fine responses. For an entirely fresh rerun, use a separate checkout and an empty equilibrium/results/holdout directory. Repeated timing values depend on hardware; compare decisions, fields, trajectories and solve counts separately from latency. Do not combine simultaneous CPU jobs when reproducing wall times. Followups run scalar-versus-port transfer, actual stopped replay, an independent sparse validation, binary diagnostics, mesh constant preparation and solver profiling. The analysis script always expects the full 128 tickets.

To qualify one concrete design problem, pass its numerical engineering requirement as --target. For example, read the frozen target without exposing the benchmark reference design to the optimizer:

    source equilibrium/env.sh
    target=$(python -c 'import json; print(json.load(open("equilibrium/results/holdout/82000.json"))["target"])')
    python equilibrium/risk/deploy.py --seed 82000 --family iid --target "$target" --audit

The CLI stops as soon as its fine-grid risk and graded connectivity tests pass; otherwise it reports the endpoint after 48 updates. --save-density writes a 12 by 24 NumPy array for that actual endpoint. --mesh-table equilibrium/results/mesh_constants.json uses the compiled coercivity value only when the finite-element operator hash matches. Omit the option to rebuild the check and charge full cold setup. The --audit flag adds an independent full-catalogue fine solve and reports its cost separately.

The frozen test driver and registration are in Git commit 7486bb7. The supplementary geometry registration is in 8a51c2c. Scripts for downloading source PDFs record errors and content hashes. The previous asset ledger covers the originally requested generative and derivative-learning papers.

Additional registered follow-ups and the reproducible development bill can be run separately:

    python equilibrium/tests/scale.py
    python equilibrium/tests/panel_anchor.py
    python equilibrium/tests/taylor.py
    python equilibrium/tests/initial_control.py
    python equilibrium/tests/cold_cli.py
    python equilibrium/tests/supplement.py
    python equilibrium/tests/verified_frontier.py
    python equilibrium/tests/rebuild.py
    python equilibrium/tests/figure_case.py

To typeset the manuscript, run pdflatex twice from equilibrium/paper on manuscript.tex. The main text is a research manuscript; no submission or author identities are attached. Research-only counterfactual audits do not enter online decision timing, and all are counted in the study cost ledger.

Check the full case archive and all published hashes without regenerating results:

    source equilibrium/env.sh
    python equilibrium/tests/archive.py

The original project archive remains reproducible at Git 4c08417. Two navigation files from that snapshot were preserved byte-for-byte under reports/initial when updating the project landing page. The two corresponding path entries in the original verification list now refer to those preserved files.
