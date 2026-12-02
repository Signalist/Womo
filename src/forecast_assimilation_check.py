"""Validate policy losses and causal equal-panel costs from the assimilation ledger."""
import csv
from math import isclose
import json
from pathlib import Path

import numpy as np

RESULTS = Path("results/icml")


def check(system, index, summary):
    with (RESULTS/f"forecast_assimilation_{system}.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    n = len(rows)
    assert n == 1024 and [int(r["episode"]) for r in rows] == list(range(3720000,3721024))
    b = n//4
    masks = {k:np.array([int(r[f"paid_{k}"]) for r in rows],dtype=bool)
             for k in ("future_cov","current_cov","table","margin","uniform")}
    assert all(mask.sum()==b for mask in masks.values())
    columns = {k:np.array([float(row[k]) for row in rows]) for k in summary["mse"]}
    original = columns["joint"]
    completed = np.array([float(r["completed_joint_mse"]) for r in rows])
    rng = np.random.default_rng(778211+index)
    ties = np.empty(n,int)
    ties[rng.permutation(n)] = np.arange(n)
    for name in ("future","current"):
        expected = sorted(range(n),key=lambda i:(-float(rows[i][f"value_{name}"]),ties[i]))[:b]
        np.testing.assert_array_equal(np.sort(expected),np.flatnonzero(masks[name+"_cov"]))
    expected_uniform = np.random.default_rng(778111+index).choice(n,b,replace=False)
    np.testing.assert_array_equal(np.sort(expected_uniform),np.flatnonzero(masks["uniform"]))
    for key,mask in masks.items():
        np.testing.assert_allclose(columns[key],np.where(mask,completed,original),rtol=0,atol=0)
    for key,values in columns.items():
        assert isclose(values.mean(),summary["mse"][key],rel_tol=1e-14)
    np.testing.assert_array_equal(columns["table_no_buy"][~masks["table"]],columns["table_choice"][~masks["table"]])
    gain = original-completed
    oracle = sum(sorted((v for v in gain if v>0),reverse=True)[:b])/original.sum()
    assert isclose(oracle,summary["hindsight_maximum_reduction"],rel_tol=1e-14)
    signed = original-columns["future_cov"]
    largest_losses = np.argsort(signed)[:10]
    retained = np.setdiff1d(np.arange(n),largest_losses)
    by_omission = {}
    omitted = np.array([bool(int(row["omitted"])) for row in rows])
    for flag in (False,True):
        subset = omitted==flag
        by_omission[str(flag).lower()] = float(signed[subset].sum()/original[subset].sum())
    return dict(num_scored_episodes=n,panels_per_policy=b,verified_assimilation_policies=len(masks),
                all_panels_positive_gains=int((gain>0).sum()),
                purchased_panels_that_help=int((signed>0).sum()),
                purchased_panels_that_hurt=int((signed<0).sum()),
                reduction_after_posthoc_removing_ten_worst=float(signed[retained].sum()/original[retained].sum()),
                relative_reduction_by_omission=by_omission,
                same_mask_assimilation_relative_reduction=float(
                    1-columns["table"].mean()/columns["table_choice"].mean()))


def main():
    summary = json.loads((RESULTS/"forecast_assimilation.json").read_text())
    result = {s:check(s,index,summary[s]) for index,s in enumerate(("burgers","reaction"))}
    (RESULTS/"forecast_assimilation_check.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__ == "__main__":
    main()
