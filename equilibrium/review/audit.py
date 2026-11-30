"""Read the archived experiments and reproduce the submission appraisal."""
import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

from propose import problem

RESULTS = Path(__file__).resolve().parents[1] / "results"
FAMILIES = ("iid", "iid-worst", "load", "load-worst", "clamp", "clamp-worst",
            "localized", "localized-worst")
CAP = 0.30


def stopped(row, method):
    overhead = row["setup"]
    judge_time = 0.
    for step in row["generators"]["galerkin"]:
        check = step["checks"][method]
        judge_time += check["seconds"]
        if check["accept"]:
            elapsed = step["online"] + overhead + judge_time
            return min(CAP, elapsed), judge_time, elapsed <= CAP
    return CAP, judge_time, False


def paired(current, comparator, index):
    a, b = np.asarray(current), np.asarray(comparator)
    def saving(x, y):
        return 1 - x.mean(axis=-1) / y.mean(axis=-1)
    wins, losses = int(np.sum(a < b)), int(np.sum(a > b))
    p = binomtest(wins, wins + losses, .5).pvalue if wins + losses else 1.
    return {"feedback_mean": float(a.mean()), "comparator_mean": float(b.mean()),
            "saving": float(saving(a, b)), "median_paired_difference_comparator_minus_feedback": float(np.median(b - a)),
            "ci95": np.quantile(saving(a[index], b[index]), [.025, .975]).tolist(),
            "wins": wins, "losses": losses, "ties": len(a) - wins - losses,
            "two_sided_sign_p": float(p)}


def paired_study():
    rows = [json.loads((RESULTS / "holdout" / f"{seed}.json").read_text())
            for seed in range(82000, 82128)]
    rng = np.random.default_rng(80013)
    groups = [np.array([i for i, row in enumerate(rows) if row["family"] == family])
              for family in FAMILIES]
    assert all(len(group) == 16 for group in groups)
    index = np.concatenate([rng.choice(group, (5000, len(group))) for group in groups], axis=1)
    streams = {m: np.asarray([stopped(row, m) for row in rows])
               for m in ("transport", "direct", "single")}
    feedback = streams["transport"]
    tests = {"capped_vs_direct": paired(feedback[:, 0], streams["direct"][:, 0], index),
             "capped_vs_single": paired(feedback[:, 0], streams["single"][:, 0], index),
             "verifier_vs_single": paired(feedback[:, 1], streams["single"][:, 1], index)}
    for field in ("solves", "seconds"):
        vals = [[row["exact"][m]["trace"][-1][field] for row in rows]
                for m in ("transport", "static")]
        tests["exact_" + field] = paired(*vals, index)
    ordered = sorted(tests.values(), key=lambda x: x["two_sided_sign_p"])
    running = 0.
    for i, outcome in enumerate(ordered):
        running = max(running, min(1., (len(ordered) - i) * outcome["two_sided_sign_p"]))
        outcome["holm_sign_p"] = running
    archived = json.loads((RESULTS / "analysis.json").read_text())
    checks = {"capped_vs_direct": archived["deploy"]["galerkin_transport_vs_direct"]["capped_gain"],
              "capped_vs_single": archived["deploy"]["galerkin_transport_vs_single"]["capped_gain"],
              "verifier_vs_single": archived["deploy"]["galerkin_transport_vs_single"]["verifier_gain"],
              "exact_solves": archived["exact"]["transport_vs_static"]["solves"],
              "exact_seconds": archived["exact"]["transport_vs_static"]["time"]}
    for key, triple in checks.items():
        np.testing.assert_allclose([tests[key]["saving"], *tests[key]["ci95"]], triple, atol=1e-12)
    initial = json.loads((RESULTS / "initial_control.json").read_text())
    keyed = {(r["seed"], r["method"]): r["capped"] for r in initial}
    sensitivity = paired(*[[keyed[(r["seed"], m)] for r in rows]
                           for m in ("transport", "single")], index)
    return {"endpoints": tests, "random_order_uniform_first_sensitivity": sensitivity,
            "hits_each": {m: int(x[:, 2].sum()) for m, x in streams.items()},
            "direct_feedback_discordant_hits": int(np.sum(feedback[:, 2] != streams["direct"][:, 2])),
            "pair_discordance_one_sided_95_upper_if_zero": 1 - .05 ** (1 / len(rows))}


def packing_audit():
    panel = json.loads((RESULTS / "panel.json").read_text())
    goals = [r for r in panel if r["method"] == "operator"]
    result = []
    for seed in range(86000, 86032):
        family = ("iid", "clamp", "localized", "load")[seed % 4]
        cat, _, _ = problem(12, seed, family, count=96)
        coeffs = np.log(cat.maps)
        distance = np.stack([np.ptp(coeffs - a, axis=1) for a in coeffs])
        for row in (r for r in goals if r["seed"] == seed):
            threshold = row["required"]
            # An explicit separated set is a lower bound on the packing number.
            # Obtaining all 96 proves the theorem's upper bound equals enumeration.
            chosen = []
            for i in range(len(coeffs)):
                if all(distance[i, j] >= threshold for j in chosen):
                    chosen.append(i)
            result.append((len(chosen), row["seen"]))
    packing, seen = np.array(result).T
    return {"goals": len(result), "catalogue_size": 96, "packing_proven_equal_96": int(sum(packing == 96)),
            "greedy_lower_min": int(min(packing)), "greedy_lower_median": float(np.median(packing)),
            "post_initialization_queries_mean": float(seen.mean()), "post_initialization_queries_max": int(seen.max())}


def scalar_propagation():
    results = []
    for n in (8, 32, 128, 512):
        z = np.linspace(-.004, .004, n // 2)
        a = np.r_[np.column_stack([2 + z, 1 - z]), np.column_stack([1 + z, 2 - z])]
        values = 1 / a.sum(axis=1)
        def upper(i):
            return values[i] * (a[i] / a).max(axis=1)
        looser = upper(0)
        after = np.minimum(looser, upper(n // 2))
        assert looser.max() > .35 and after.max() < .35
        results.append({"n": n, "upper_after_first": float(looser.max()),
                        "upper_after_second": float(after.max())})
    return results


if __name__ == "__main__":
    print(json.dumps({"paired": paired_study(), "packing": packing_audit(),
                      "scalar_two_cluster": scalar_propagation()}, indent=2))
