"""Resolve the hidden-field reading benefit into correction magnitude and residual alignment."""
import numpy as np
import pandas as pd

from wake_stats import OUT
from selection_data import SCENES


def summarize(scene):
    keys = ["sim","start","window","re","model","phase","count"]
    response = pd.read_csv(OUT/f"{scene}_response.csv.gz")
    scores = pd.read_csv(OUT/f"{scene}_selection_test.csv.gz")
    by_phase = scores.pivot(index=keys,columns="branch",values="sse").reset_index()
    merged = response.merge(by_phase, on=keys, validate="one_to_one")
    assert len(merged)==len(response)==len(scores)//3
    np.testing.assert_allclose(merged.S-merged.O,2*merged.dot-merged.delta_squared,rtol=1e-9,atol=1e-9)
    components=["S","O","dot","delta_squared"]
    cases = merged.groupby(["model","re","sim","start"])[["count",*components]].sum()
    per_case = cases[components].div(cases["count"],axis="index")
    means = per_case.groupby(level=["model","re","sim"]).mean().groupby(level=["model","re"]).mean().groupby(level="model").mean()
    means["relative_magnitude"] = np.sqrt(means.delta_squared / means.S)
    norm=np.sqrt(means.delta_squared * means.S)
    means["alignment"] = means.dot / norm.where(norm>0)
    means["fractional_gain_pooled"] = 1-means.O / means.S
    normal=norm>0
    np.testing.assert_allclose(means.loc[normal,"fractional_gain_pooled"],
                               (2*means.alignment*means.relative_magnitude-means.relative_magnitude**2)[normal],
                               rtol=1e-9,atol=1e-12)
    assert means.loc[~normal,"fractional_gain_pooled"].eq(0).all()
    means.to_csv(OUT/f"{scene}_reading_response.csv")
    return means


if __name__=="__main__":
    for scene in SCENES:
        print(scene,summarize(scene).to_string())
