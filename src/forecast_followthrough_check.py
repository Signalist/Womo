"""Reconstruct budgets, realized losses and future utility from saved rows."""
import csv
from fractions import Fraction
from math import comb, isclose
import json
from pathlib import Path

import numpy as np

from ranked_reserve_check import cdf_numerator
from sparse_purchase import audit_ranking, sparse_size

RESULTS = Path("results/icml")


def check(system, index, summary):
    with (RESULTS/f"forecast_followthrough_{system}.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    n = len(rows)
    b = n//4
    assert n == 512 and [int(r["trajectory"]) for r in rows] == list(range(3310000,3310512))
    assert sorted({r["regime"] for r in rows}) == ["fixed","jump","return","slow"]
    priorities = sorted(range(n), key=lambda i: (float(rows[i]["margin"]), i))[:b]
    errors = np.array([int(r["current_error"]) for r in rows])
    changed = np.array([r["preview_model"] != r["completed_model"] for r in rows])
    assert np.all(changed[errors == 1])
    paid, cert = audit_ranking(np.array(priorities), n, lambda indices: errors[indices],
                              np.random.default_rng(635346+index), alpha=Fraction(1,40))
    current_oracle = min(b,int(errors.sum()))
    assert cert == summary["audit"] and current_oracle == summary["oracle_current"]
    expected = dict(adaptive=set(paid.tolist()),direct=set(priorities),
                    uniform=set(np.random.default_rng(838225+index).choice(n,b,replace=False)))
    for policy, subset in expected.items():
        assert len(subset)==b
        for i, row in enumerate(rows):
            bought = bool(int(row[f"bought_{policy}"]))
            assert bought == (i in subset)
            assert float(row[policy]) == float(row["future_completed_mse" if bought else "preview"])
    m = n-b+cert["reserve"]
    s, x = cert["reserve"],cert["tail_hits"]
    permitted_tail_total = b-cert["core_hits"]
    # Verify the denominator cap is justified even with exact integer tails.
    assert 40*cdf_numerator(m,s,permitted_tail_total,x) > comb(m,s)

    losses = {k:np.array([float(r[k]) for r in rows])
              for k in ("preview","adaptive","direct","uniform","fixed","future_completed_mse")}
    gains = losses["preview"]-losses["future_completed_mse"]
    positive = sorted((g for g in gains if g>0),reverse=True)
    loss_if_oracle = losses["preview"].mean() - sum(positive[:b])/n
    assert isclose(loss_if_oracle,summary["future_oracle_mse"],rel_tol=1e-14)
    diagnostic = {}
    for policy in ("adaptive","direct","uniform"):
        actual_gain = losses["preview"]-losses[policy]
        diagnostic[policy] = dict(corrected=int(errors[list(expected[policy])].sum()),
                                  future_better=int(np.count_nonzero(actual_gain>0)),
                                  future_worse=int(np.count_nonzero(actual_gain<0)),
                                  net_gain_share=float(actual_gain.sum()/sum(positive[:b])),
                                  positive_gain_largest_case_share=float(actual_gain.max()/actual_gain[actual_gain>0].sum()))
        assert isclose(losses[policy].mean(),summary["policies"][policy]["mse"],rel_tol=1e-14)
    # The pilot cannot reach enough hits to leave the reserve cap at this budget,
    # so integrate both sampling stages exactly on the two fixed archives.
    assert sparse_size(b,b-b//4,Fraction(1,40))==b//4
    tail_probability = cert["reserve"]/m
    membership = np.full(n,tail_probability)
    membership[priorities[:b//2]] = 1.
    membership[priorities[b//2:]] = (1+tail_probability)/2
    assert isclose(membership.sum(),b)
    expected_adaptive_mse = losses["preview"].mean()-(gains*membership).mean()
    expected_uniform_mse = losses["preview"].mean()-gains.mean()*b/n
    return dict(current_count=int(errors.sum()),oracle_current=current_oracle,
                changed_without_counting_as_current_error=int(np.sum(changed & (errors==0))),
                beneficial_switches=len(positive),
                harmful_switches=int((gains<0).sum()),
                hindsight_gain_vs_preview=float(1-loss_if_oracle/losses["preview"].mean()),
                hindsight_gain_vs_fixed=float(1-loss_if_oracle/losses["fixed"].mean()),
                fixed_archive_expected_mse=dict(adaptive=float(expected_adaptive_mse),
                                                uniform=float(expected_uniform_mse)),
                policies=diagnostic)


def main():
    results = json.loads((RESULTS/"forecast_followthrough.json").read_text())
    checked = {system: check(system,i,results[system]) for i,system in enumerate(("burgers","reaction"))}
    (RESULTS/"forecast_followthrough_check.json").write_text(json.dumps(checked,indent=2)+"\n")


if __name__ == "__main__":
    main()
