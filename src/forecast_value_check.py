"""Rebuild allocations and scores from the calibration and trial ledgers."""
import csv
from math import isclose
import json
from pathlib import Path

import numpy as np

RESULTS = Path("results/icml")
POLICIES = ("fixed","preview_value","value","uniform","margin","current")


def check(system,index,summary):
    with (RESULTS/f"forecast_value_{system}.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    n = len(rows)
    b = n//4
    ids = list(range(n))
    assert n == 2048 and [int(row["episode"]) for row in rows] == list(range(3710000,3712048))
    assert sum(map(sum,summary["calibration_cells"]))==n
    values = [float(r["value_priority"]) for r in rows]
    margins = [float(r["margin"]) for r in rows]
    bc = summary["preview_model"]
    ac = summary["completed_model"]
    fixed = ("joint","frozen","hip").index(summary["fixed"])
    sizes = dict(value=set(sorted(ids,key=lambda i:(-values[i],i))[:b]),
                 uniform=set(np.random.default_rng(448019+index).choice(n,b,replace=False)),
                 margin=set(sorted(ids,key=lambda i:(margins[i],i))[:b]))
    sizes["current"] = sizes["margin"]
    checked = {k:[] for k in POLICIES}
    realized_gain = []
    full_gain = []
    preview_cells = []
    for i,r in enumerate(rows):
        a,c = int(r["preview_cell"]),int(r["completed_cell"])
        preview_cells.append(a)
        labels = tuple(float(r[f"future_{k}"]) for k in ("joint","frozen","hip"))
        assert values[i] == summary["estimated_values"][a]
        options = dict(fixed=fixed,preview_value=bc[a])
        for key,paid in sizes.items():
            assert (i in paid)==bool(int(r[f"bought_{key}"]))
            options[key] = ac[a][c] if i in paid else bc[a]
        options["current"] = int(r["completed_winner" if i in sizes["current"] else "preview_winner"])
        for k,j in options.items():
            assert int(r[f"choice_{k}"])==j
            observed = float(r[f"loss_{k}"])
            assert observed == labels[j] >= 0
            checked[k].append(observed)
        full_gain.append(labels[bc[a]]-labels[ac[a][c]])
        realized_gain.append(labels[bc[a]]-labels[options["value"]])
    for key,losses in checked.items():
        assert isclose(np.mean(losses),summary["policies"][key]["mse"],rel_tol=1e-14)
        if key in summary["comparisons"]:
            ratio = 1 - np.mean(checked["value"])/np.mean(losses)
            assert isclose(ratio,summary["comparisons"][key]["reduction"],abs_tol=1e-14)
    chance = np.sort(np.maximum(0,full_gain))[::-1][:b].sum()/n
    assert isclose(chance,summary["oracle_improvement_from_preview"],rel_tol=1e-14)
    # Marginalize the fixed-order tie rule within each equal priority group.
    mean_random_ties = 0.
    occupied = 0
    marginal_omitted = 0.
    priorities = np.array(values)
    for score in sorted(set(values),reverse=True):
        group = np.flatnonzero(priorities==score)
        selected = min(b-occupied,len(group))
        fraction = selected/len(group)
        mean_random_ties += np.sum(np.array(full_gain)[group])*fraction/n
        marginal_omitted += int(np.sum(group>=n//2))*fraction
        occupied += selected
    assert occupied==b
    # Hindsight knows each cell's mean, but cannot rank individuals inside it.
    cell_ids = np.array(preview_cells)
    full_gain = np.array(full_gain)
    grouped = []
    for cell in range(9):
        gains = full_gain[cell_ids==cell]
        if len(gains):
            grouped.append((float(gains.mean()),len(gains)))
    remaining = b
    achievable_by_cell = 0.
    for mean,count in sorted(grouped,reverse=True):
        take = min(remaining,count)
        achievable_by_cell += take*max(0.,mean)/n
        remaining -= take

    return dict(
        saved_forecasts_checked=n*len(POLICIES),
        positive_value_cases=sum(v>1e-13 for v in values),
        total_future_improvement=float(np.sum(realized_gain)),
        per_purchase_future_improvement=float(np.sum(realized_gain)/b),
        observed_omitted_term_purchases=sum(i>=n//2 for i in sizes["value"]),
        exact_expected_omitted_term_purchases_with_uniform_ties=marginal_omitted,
        exact_expected_mse_with_uniform_ties=float(np.mean(checked["preview_value"])-mean_random_ties),
        oracle_relative_improvement_from_preview=float(chance/np.mean(checked["preview_value"])),
        cellwise_hindsight_relative_improvement=float(achievable_by_cell/np.mean(checked["preview_value"])),
    )


def main():
    summary = json.loads((RESULTS/"forecast_value.json").read_text())
    results = {system:check(system,index,summary[system])
               for index,system in enumerate(("burgers","reaction"))}
    (RESULTS/"forecast_value_check.json").write_text(json.dumps(results,indent=2)+"\n")


if __name__=="__main__":
    main()
