"""Evaluate fixed regressions on held-out Wuppertal devices and resample source batches."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path("results/icml")


def features(events, layout, updated):
    anchor = events.anchor.to_numpy()
    old, new = events.old.to_numpy(), events.new.to_numpy()
    ratio = new / old
    columns = [anchor, old, new, ratio, np.log1p(events.rest_s)]
    if layout != "pooled":
        difference = anchor - events[layout].to_numpy()
        columns.extend([difference, difference * ratio])
    if updated:
        columns.append(events.fresh.to_numpy() - anchor)
    return np.column_stack(columns)


def main():
    train, test = [pd.read_csv(ROOT / f"wuppertal_{s}_events.csv.gz") for s in ("dev", "test")]
    assert not set(train.cell).intersection(test.cell) and set(train.batch) == {1}
    pairs = test[["batch","cell","file","event"]].copy()
    target = test.target - test.anchor
    labels = train.target - train.anchor
    threshold = np.median(np.abs(labels))
    pairs["target_change"] = target
    pairs["class_high"] = np.abs(target) > threshold
    cells = []
    for layout in ("pooled", "rest", "cross"):
        for updated in (False, True):
            key = layout + ("_fresh" if updated else "_blind")
            model = make_pipeline(StandardScaler(), Ridge(alpha=.001))
            model.fit(features(train, layout, updated), labels)
            prediction = model.predict(features(test, layout, updated))
            pairs[key] = prediction
            scored = pairs[["batch","cell"]].assign(
                mae_mV=1000*np.abs(prediction-target),
                decision_error=(np.abs(prediction)>threshold)!=pairs.class_high,
                high=pairs.class_high,
            )
            summary = scored.groupby(["batch","cell"]).agg(
                mae_mV=("mae_mV","mean"), decision_error=("decision_error","mean"),
                high=("high","mean"), n=("high","size")).reset_index()
            cells.append(summary.assign(model=key))
    cells = pd.concat(cells, ignore_index=True)
    cells.to_csv(ROOT / "wuppertal_cells.csv", index=False)
    pairs.to_csv(ROOT / "wuppertal_predictions.csv.gz",index=False,compression=dict(method="gzip",mtime=0))
    rng = np.random.default_rng(73923)
    rows = []
    for metric in ("mae_mV", "decision_error"):
        by_cell = cells.pivot(index=["batch","cell"],columns="model",values=metric)
        by_cell["history_blind"] = by_cell.rest_blind - by_cell.cross_blind
        by_cell["history_fresh"] = by_cell.rest_fresh - by_cell.cross_fresh
        by_cell["attenuation"] = by_cell.history_blind - by_cell.history_fresh
        by_cell["fresh_vs_pooled_blind"] = by_cell.pooled_blind - by_cell.pooled_fresh
        by_cell["cross_vs_pooled_blind"] = by_cell.pooled_blind - by_cell.cross_blind
        sums = by_cell.groupby(level="batch").sum()
        sizes = by_cell.groupby(level="batch").size()
        batch_indices = rng.integers(len(sizes),size=(20000,len(sizes)))
        for col in by_cell:
            boot = sums[col].to_numpy()[batch_indices].sum(axis=1)/sizes.to_numpy()[batch_indices].sum(axis=1)
            lo, hi = np.quantile(boot,[.025,.975])
            rows.append(dict(metric=metric,contrast=col,estimate=by_cell[col].mean(),lo=lo,hi=hi,
                             devices=len(by_cell),batches=len(sizes),transitions=len(test),
                             development_cells=train.cell.nunique(),development_transitions=len(train),
                             train_threshold_V=threshold,actual_positive=int(pairs.class_high.sum())))
    pd.DataFrame(rows).to_csv(ROOT / "wuppertal_effects.csv",index=False)


if __name__ == "__main__":
    main()
