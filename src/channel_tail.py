"""Exploratory tail risks across recorded windows using the design-conditional squared error."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


OUT = Path("results/icml")
MODELS = ("native_pilot","oblique","orthogonal","three")


def groups(data):
    rows = []
    for (subject, place, design), group in data[data.design.isin(MODELS)].groupby(["subject","place","design"]):
        values = np.sort(group.mse.to_numpy())[::-1]
        mass = .05*len(values)
        whole = int(mass)
        tail = (values[:whole].sum() + (mass-whole)*values[whole])/mass
        rows.append(dict(subject=subject,place=place,design=design,tail_mse=tail,windows=len(values)))
    return pd.DataFrame(rows)


def raw():
    hapt = pd.read_csv(OUT/"imu_raw.csv.gz").assign(place="waist")
    frames = [groups(hapt).assign(panel="HAPT")]
    paths = sorted(Path("data/packet_value/pamap/scores").glob("*.csv.gz"))
    if len(paths)!=9:
        raise ValueError("Need window scores for all nine PAMAP2 participants")
    for path in paths:
        frames.append(groups(pd.read_csv(path)).assign(panel="PAMAP2"))
    pd.concat(frames,ignore_index=True).to_csv(OUT/"imu_tail_subjects.csv",index=False)


def stats():
    scores = pd.read_csv(OUT/"imu_tail_subjects.csv")
    result = []
    rng = np.random.default_rng(63128)
    for panel, data in scores.groupby("panel"):
        risk = data.groupby(["subject","design"]).tail_mse.mean().unstack()
        idx = rng.integers(len(risk),size=(60000,len(risk)))
        draws = {name:risk[name].to_numpy()[idx].mean(axis=1) for name in MODELS}
        paired = np.sqrt(draws["three"]/np.minimum(draws["oblique"],draws["orthogonal"]))
        lo,hi = np.quantile(paired,[.025,.975])
        summary = np.sqrt(risk.mean())
        result.append(dict(panel=panel,**summary,relative=summary.three/min(summary.oblique,summary.orthogonal),
                           lower=lo,upper=hi))
    result = pd.DataFrame(result)
    result.to_csv(OUT/"imu_tail_summary.csv",index=False)
    print(result.to_string(index=False))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=("raw","stats"))
    if parser.parse_args().stage=="raw": raw()
    else: stats()
