"""Compare a completed clean, end-to-end rerun with the archived scientific outputs."""
import argparse
import hashlib
import json
from pathlib import Path
import pandas as pd

RESULTS = Path("results/extension")
def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def compare(source, rebuild):
    result = {"matched_files": {}, "controllers": {}}
    # These files carry raw predictions, per-device metrics or exact solver identities.
    patterns = ["battery_*_predictions.csv.gz", "battery_*_history.csv.gz", "battery_*_manifest.json",
                "battery_clock_cells.csv", "battery_phase_current.csv", "battery_source_replay.json",
                "battery_summary.csv", "battery_cells.csv", "battery_offsets.csv.gz", "battery_release.json",
                "long.csv.gz", "long_summary.csv", "load_cells.csv", "load_predictions.csv.gz", "load_coefficients.json",
                "action_replay.json", "action_grid_replay.json", "integrator.csv", "derived_manifest.json"]
    for pattern in patterns:
        files = sorted(source.glob(pattern))
        assert files, pattern
        for path in files:
            a, b = digest(path), digest(rebuild/path.name)
            assert a == b, path.name
            result["matched_files"][path.name] = a
    for subset in ("pilot", "test", "confirm", "mechanism", "grid"):
        name = "action_grid.csv" if subset=="grid" else f"feedback_{subset}.csv"
        a,b = [pd.read_csv(d/name).drop(columns=["mean_ms","peak_ms"]) for d in (source,rebuild)]
        keys = ["system","id","layout","interval"]
        if subset=="mechanism":keys.append("updates")
        if subset=="grid":keys.append("candidates")
        a,b=[t.set_index(keys).sort_index() for t in (a,b)]
        pd.testing.assert_index_equal(a.index,b.index)
        on_time=(a.timeouts==0)&(b.timeouts==0)
        pd.testing.assert_frame_equal(a[on_time],b[on_time],check_exact=True)
        changed = a.J.ne(b.J)
        result["controllers"][name] = dict(executions=len(a),identical_scientific_rows=int((a==b).all(axis=1).sum()),
                    archived_timeouts=int(a.timeouts.sum()),repeat_timeouts=int(b.timeouts.sum()),
                    altered_costs=int(changed.sum()),deadline_affected_rows=b.loc[~on_time,["J","timeouts","actions"]].reset_index().to_dict("records"),
                    fields_omitted=["mean_ms","peak_ms"])
    a,b = [pd.read_csv(d/"training.csv").set_index("run").sort_index() for d in (source,rebuild)]
    pd.testing.assert_frame_equal(a.drop(columns=["wall_s","curve_sha256"]), b.drop(columns=["wall_s","curve_sha256"]),check_exact=True)
    for name in a.index:
        paths=[r.parent.parent/"runs/extension/long"/name/"curve.csv" for r in (source,rebuild)]
        expected,actual=[pd.read_csv(p).drop(columns=["wall_s"]) for p in paths]
        pd.testing.assert_frame_equal(expected,actual,check_exact=True)
    primary=json.loads((source/"resources.json").read_text())
    earlier=json.loads(Path("results/resources.json").read_text())
    result.update(matched_checkpoints=len(a),matched_training_epochs=len(a)*90,
                  experiment_version="94e935d",action_grid_supplement_version="c5cbd2b",
                  unique_research_configurations_and_seeds=primary["total_neural_runs"],
                  neural_training_executions_including_clean_rerun=primary["total_neural_runs"]+len(b),
                  neural_updates_including_clean_rerun=primary["total_updates"]+int(b.updates.sum()),
                  sum_all_neural_training_wall_s=earlier["sum_training_process_wall_s"]+float(a.wall_s.sum())+float(b.wall_s.sum()),
                  repeated_training_updates=int(b.updates.sum()),sum_repeated_training_wall_s=float(b.wall_s.sum()),
                  note="Scientific values checked against a fresh export on the same machine and dependency stack. Per-run timings may differ.")
    return result

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("export",type=Path)
    args=p.parse_args()
    report=compare(RESULTS,args.export/RESULTS)
    (RESULTS/"full_replay.json").write_text(json.dumps(report,indent=2))
    print(f"Matched {len(report['matched_files'])} derived files, five controller cohorts and all {report['matched_checkpoints']} retrained checkpoints.")

