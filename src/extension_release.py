"""Package the training evidence and slim clock columns needed for data-free statistical replay."""
import hashlib
import json
import tarfile
from pathlib import Path
import pandas as pd

OUT = Path("results/extension")
RUNS = Path("runs/extension/long")

def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def main():
    frames = []
    for split in ("dev","room","hot"):
        df = pd.read_csv(Path("data/nasa_rw") / f"events_{split}.csv.gz",
                         usecols=["cell","step","rest_start_gap"])
        frames.append(df.assign(split=split))
    pd.concat(frames).to_csv(OUT/"battery_offsets.csv.gz",index=False,compression=dict(method="gzip",mtime=0))
    rows = []
    with tarfile.open(OUT/"training.tar.gz","w:gz") as archive:
        for folder in sorted(RUNS.iterdir()):
            curve = pd.read_csv(folder/"curve.csv")
            assert len(curve) == 90 and curve.val.notna().all()
            for name in ("curve.csv","best.pt"):
                archive.add(folder/name,arcname=folder.name+"/"+name)
            rows.append(dict(run=folder.name,epochs=len(curve),updates=32*len(curve),
                             checkpoint_sha256=sha(folder/"best.pt"),curve_sha256=sha(folder/"curve.csv"),
                             best_epoch=int(curve.loc[curve.val.idxmin(),"epoch"]),
                             best_val=curve.val.min(),first_val=curve.val.iloc[0],wall_s=curve.wall_s.iloc[-1]))
    assert len(rows) == 20
    table=pd.DataFrame(rows)
    table.to_csv(OUT/"training.csv",index=False)
    previous=json.loads(Path("results/resources.json").read_text())
    actual_data=sum(f.stat().st_size for f in Path("data").rglob("*") if f.is_file())
    budget=dict(new_neural_runs=len(table),new_updates=int(table.updates.sum()),
                total_neural_runs=len(table)+previous["model_training_runs"],
                total_updates=int(table.updates.sum())+previous["train_updates"],
                sum_new_training_wall_s=float(table.wall_s.sum()),old_release_bytes=previous["downloaded_release_bytes"],
                new_downloaded_release_bytes=Path("data/nasa_rw/NASA-RW.zip").stat().st_size,
                project_data_payload_bytes=actual_data, gpu_jobs=0,gpu_hours=0,
                gpu_preflight="BLOCKED expired qzcli native OAuth; no GPU job submitted",
                training_time_basis="Sum of wall seconds across individual neural training processes. Runs overlap. CPU billing not metered.")
    (OUT/"resources.json").write_text(json.dumps(budget,indent=2))
    manifest=[]
    for path in sorted([*Path("data").glob("long_*.npz"),*Path("data/nasa_rw").glob("events_*.csv.gz")]):
        manifest.append(dict(file=str(path),bytes=path.stat().st_size,sha256=sha(path)))
    (OUT/"derived_manifest.json").write_text(json.dumps(manifest,indent=2))

if __name__ == "__main__":
    main()

