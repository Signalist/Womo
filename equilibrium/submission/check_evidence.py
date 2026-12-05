"""Recompute the manuscript's holdout comparisons from locked numerical records."""

import csv
from collections import defaultdict
from decimal import Decimal
from fractions import Fraction
import json
from pathlib import Path


REUSE = Path(__file__).resolve().parents[1] / "reuse"
RULES = {"archived", "full-calibration"} | {
    f"{info}-{rule}"
    for info in ("unconditional", "pressure-code", "overlap-codes")
    for rule in ("lower", "midpoint", "minimax")
}
CONTROLS = ("archived", "unconditional-midpoint", "pressure-code-midpoint")


def records(name):
    with (REUSE / name).open() as f:
        yield from csv.DictReader(f)


def pressure_labels(four_bank):
    labels = defaultdict(set)
    n = 0
    for row in records("sparse-regret-selection-shift-pressure.csv"):
        key = tuple(row[k] for k in ("cohort", "family", "section", "banks"))
        target = int(row["target"])
        head, flow, cap = (Decimal(row[col]) for col in ("pressure_head", "pressure_flow", "cap"))
        verdict = int(row["label"])
        assert abs(head-flow) <= Decimal("2e-8") * max(abs(head), abs(flow))
        assert verdict in (-1, 1)
        assert (1 if head <= cap else -1) == verdict == (1 if flow <= cap else -1)
        assert target not in labels[key]
        labels[key].add(target)
        n += 1
    assert set(labels) == four_bank
    assert all(targets == set(range(23)) for targets in labels.values())
    return n


def service_audit():
    setting_rules = defaultdict(dict)
    outlet_choices = defaultdict(set)
    sections = defaultdict(lambda: defaultdict(Decimal))
    family = defaultdict(Decimal)
    for row in records("sparse-regret-selection-holdout.csv"):
        context = tuple(row[k] for k in ("cohort", "family", "section", "holdout", "banks"))
        meters, guaranteed, witnessed = (int(row[k]) for k in ("meters", "guaranteed", "witnessed"))
        lower = meters + Decimal("1.5")*(23-witnessed)
        upper = meters + Decimal("1.5")*(23-guaranteed)
        assert lower == Decimal(row["online_lower"]) == upper == Decimal(row["online_upper"])
        rule = row["rule"]
        assert rule not in setting_rules[context]
        setting_rules[context][rule] = upper
        outlet_choices[context[:4]].add(context[-1])
        sections[context[:4]][rule] += upper
        family[row["family"], row["holdout"], rule] += upper
    assert len(setting_rules) == 38*(32+16)
    assert len(outlet_choices) == 2*38
    assert all(len(banks) == (16 if key[-1] == "four-bank" else 32)
               for key, banks in outlet_choices.items())
    locks = json.loads((REUSE / "sparse-regret-selection-lock.json").read_text())
    assert len(locks) == 38
    for *_, layouts in locks:
        assert layouts["full-calibration"] == layouts["overlap-codes-midpoint"]
    for choices in setting_rules.values():
        assert set(choices) == RULES
        assert choices["full-calibration"] == choices["overlap-codes-midpoint"]
    posted = {}
    for row in records("sparse-regret-selection-cost.csv"):
        key = row["family"], row["holdout"], row["rule"]
        assert key not in posted
        posted[key] = Decimal(row["online_upper"])
    assert dict(family) == posted
    results = []
    for (name, split) in sorted({(x[0], x[1]) for x in posted}):
        groups = [cost for (_, f, _, s), cost in sections.items() if (f, s) == (name, split)]
        comparison = {}
        for rule in CONTROLS:
            deltas = [g["full-calibration"] - g[rule] for g in groups]
            comparison[rule] = {
                "online_cost": str(posted[name, split, rule]),
                "full_minus_control": str(sum(deltas)),
                "sections_full_cheaper": sum(d < 0 for d in deltas),
                "sections_equal": deltas.count(0),
                "sections_full_more_expensive": sum(d > 0 for d in deltas),
            }
        results.append({
            "family": name, "holdout": split, "sections": len(groups),
            "full_calibration_cost": str(posted[name, split, "full-calibration"]),
            "controls": comparison,
        })
    four_bank = {(co, f, section, bank) for co, f, section, split, bank in setting_rules if split == "four-bank"}
    labels = pressure_labels(four_bank)
    assert labels == 13984
    return {
        "rule_setting_records": len(setting_rules)*len(RULES),
        "four_bank_pressure_labels": labels,
        "comparisons": results,
    }


def calibration_audit():
    groups = defaultdict(list)
    for row in records("noisy-overlap-calibration.csv"):
        if Decimal(row["error"]) == Decimal(".0025") and row["profile"] in ("offset", "alternating"):
            assert Decimal(row["actual_regret"]) <= Decimal(row["regret_bound"])
            groups[row["profile"], row["representation"]].append(Decimal(row["regret_bound"]))
    assert set(groups) == {(p, r) for p in ("offset", "alternating") for r in ("raw", "coarse")}
    return {
        f"{profile}-{representation}": {"sections": len(values), "zero_regret": values.count(0)}
        for (profile, representation), values in sorted(groups.items())
    }


def pilot_audit():
    results = []
    for row in records("conservation-pilot-families.csv"):
        setup = Fraction(row["pilot_setup"])
        local = setup + Fraction(row["uniform_pilot_local"])
        conservation = setup + Fraction(row["uniform_pilot_conservation"])
        results.append({
            "cohort": row["cohort"], "family": row["family"],
            "local_total": f"{float(local):.2f}",
            "conservation_total": f"{float(conservation):.2f}",
            "percent_saving": f"{float(100*(local-conservation)/local):.2f}",
        })
    assert len(results) == 6
    return results


if __name__ == "__main__":
    print(json.dumps({
        "service": service_audit(),
        "calibration": calibration_audit(),
        "one_profile": pilot_audit(),
    }, indent=2))
