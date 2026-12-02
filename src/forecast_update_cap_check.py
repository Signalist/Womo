"""Check panel ranking, capped weights and squared-error decomposition."""
import argparse
import csv
import json
from math import isclose
from pathlib import Path

import numpy as np

RESULTS = Path("results/icml")
CAPS = ("forecast_cap","innovation_cap","state_cap")


def check(system,summary,name,start):
    with (RESULTS/f"{name}_{system}.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    n = len(rows)
    assert n==2048 and [int(r["episode"]) for r in rows]==list(range(start,start+2048))
    expected = set(sorted(range(n),key=lambda i:(-float(rows[i]["priority"]),i))[:n//4])
    stats = summary["parameters"]
    keys = tuple(summary["mse"])
    total = dict.fromkeys(keys,0.)
    q = []
    forecast_displacement = []
    state_displacement = []
    signed_full, signed_capped = [], []
    for i,row in enumerate(rows):
        paid = i in expected
        assert bool(int(row["paid"]))==paid
        base = float(row["none"])
        squared = float(row["squared"])
        linear = float(row["linear"])
        attention = dict(full=1.,constant=stats["constant"])
        for name in CAPS:
            cap = stats[name]
            norm = float(row[f"norm_{name}"])
            attention[name] = (0. if cap==0 else min(1.,cap/norm)
                               if cap is not None and norm>0 else 1.)
        for name,w in attention.items():
            weight = w if paid else 0.
            assert isclose(float(row[f"weight_{name}"]),weight,rel_tol=1e-14)
            actual = float(row[name])
            reconstructed = base+weight*(weight*squared-linear)
            assert isclose(actual,reconstructed,rel_tol=1e-12,abs_tol=1e-14)
            total[name] += actual
        total["none"] += base
        if paid:
            q.append(float(row["norm_forecast_cap"]))
            signed_full.append(base-float(row["full"]))
            signed_capped.append(base-float(row["forecast_cap"]))
            assert isclose(q[-1]**2,squared,rel_tol=1e-13)
            forecast_displacement.append(attention["forecast_cap"]*q[-1])
            state_displacement.append(attention["state_cap"]*q[-1])
            cap = stats["forecast_cap"]
            if cap is not None:
                assert forecast_displacement[-1] <= cap+1e-14
                added_mse_bound = 2*base**.5*cap+cap**2
                assert float(row["forecast_cap"])-base<=added_mse_bound+1e-14
    for key in total:
        assert isclose(total[key]/n,summary["mse"][key],rel_tol=1e-12)
    for key,entry in summary["contrasts"].items():
        assert isclose(1-total["forecast_cap"]/total[key],entry["reduction"],abs_tol=1e-12)
    largest = np.argsort(q)[-len(q)//10:]
    a,b = np.array(signed_full),np.array(signed_capped)
    return dict(panels_checked=len(q),largest_corrections_count=len(largest),
                full_net_gain_among_largest=float(a[largest].sum()),
                clipped_net_gain_among_largest=float(b[largest].sum()),
                full_increased_error_count=int((a<0).sum()),
                clipped_increased_error_count=int((b<0).sum()),
                full_worst_added_mse=float(max(0,-a.min())),
                clipped_worst_added_mse=float(max(0,-b.min())),
                max_forecast_displacement=max(forecast_displacement),
                max_displacement_with_state_cap=max(state_displacement))


def main(transfer):
    name = "forecast_cap_transfer" if transfer else "forecast_update_cap"
    start = 3750000 if transfer else 3740000
    summary = json.loads((RESULTS/f"{name}.json").read_text())
    result = {s:check(s,entry,name,start) for s,entry in summary.items()}
    (RESULTS/f"{name}_check.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--transfer",action="store_true")
    main(parser.parse_args().transfer)
