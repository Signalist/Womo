"""Audit scarce forecast completions against the top-budget MAE correction oracle."""
import argparse
import json

import numpy as np

from envelope_audit import ALPHA, CONFIG, DOMAINS, RESULTS, SCALE, top
from native_paid_bounds import archive_windows, replay_rank
from native_swap_audit import field_forecasts, field_rank, velocity
from severity_audit import kl_upper, upper_oracle

CUTOFFS = CONFIG / "cutoff_values.json"
DIVISORS = {"weather": 32, "shear_flow": 64, "planetswe": 64}
PUBLIC_COLUMNS = ("priority", "mae_gap", "low", "high", "legacy_margin")


def visible_choice(visible_error, channels, q):
    unit_losses = visible_error.reshape(len(visible_error), -1, channels, visible_error.shape[-1]).sum(axis=2)
    local_loss = unit_losses.sum(axis=1)
    winner = local_loss.argmin(axis=1)
    leave_one_out = (local_loss[:, None] - unit_losses).argmin(axis=2)
    held_out_loss = np.take_along_axis(unit_losses, leave_one_out[..., None], axis=2)[..., 0]
    current_loss = np.take_along_axis(unit_losses, winner[:, None, None], axis=2)[..., 0]
    priority = np.maximum(held_out_loss - current_loss, 0).sum(axis=1) / q
    ordered_loss = np.sort(local_loss, axis=1)
    gap = (ordered_loss[:, 1] - ordered_loss[:, 0]) / q

    return winner, priority, gap, local_loss


def window_marks(issued, target, seen, legacy_margin, legacy_winner, channels):
    row = np.arange(len(issued))
    q = issued.shape[1]
    winner, priority, gap, local_loss = visible_choice(abs(target[:, seen, None] - issued[:, seen]), channels, q)
    known_contrast = (local_loss[row, winner, None] - local_loss) / q
    hidden_width = abs(issued[row, :, winner][:, ~seen, None] - issued[:, ~seen]).sum(axis=1) / q
    low = (known_contrast - hidden_width).max(axis=1)
    high = (known_contrast + hidden_width).max(axis=1)
    full_loss = abs(target[..., None] - issued).mean(axis=1)
    best = full_loss.min(axis=1)
    return np.column_stack((priority, gap, low, high, legacy_margin,
                            full_loss[row, winner] - best, full_loss[row, legacy_winner] - best))


def weather_marks(issued, anchor, target, transform):
    margin, winner = replay_rank(issued, anchor, target, transform)
    marks = window_marks(issued, target, np.arange(18) < 12, margin, winner, channels=3)
    return margin, marks


def field_marks(raw):
    issued, target = field_forecasts(raw)
    margin, winner = field_rank(issued, target)
    visible = np.full((8, 8, 2), False)
    visible[1::4, 1::4] = True
    return window_marks(issued.reshape(len(winner), -1, 3), target.reshape(len(winner), -1),
                        visible.ravel(), margin, winner, channels=2)


def inputs(calibration):
    tag, year = ("sparse", 2022) if calibration else ("cutoff", 2025)
    weather_sources = json.loads((CONFIG / f"{tag}_weather.json").read_text())
    metadata, _, values = archive_windows(weather_sources, year, weather_marks)
    yield "weather", values, [{**entry, "windows": entry.get("windows", 0)} for entry in metadata]
    field_sources = json.loads((CONFIG / f"{tag}_fields.json").read_text())
    for name in DOMAINS[1:]:
        sources = [row for row in field_sources if row["dataset"] == name]
        assert len(sources) == 4
        marks = [field_marks(velocity(row)) for row in sources]
        groups = [dict(unit=row["filename"], windows=len(value)) for row, value in zip(sources, marks, strict=True)]
        yield name, np.concatenate(marks), groups


def normalized(marks, scale):
    marks = marks.copy()
    marks[:, [2, 3, 5, 6]] = np.clip(marks[:, [2, 3, 5, 6]] / scale, 0, 1)
    low, high, gain = marks[:, [2, 3, 5]].T
    assert ((low <= gain + 1e-11) & (gain <= high + 1e-11)).all()
    return marks


def fit():
    scales = json.loads(SCALE.read_text())
    payload = {}
    for name, marks, _ in inputs(True):
        y = normalized(marks, scales[name])[:, 5]
        budget = len(y) // DIVISORS[name]
        kth = len(y) - budget
        payload[name] = float(np.partition(y, kth)[kth])
    content = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    if CUTOFFS.exists():
        assert CUTOFFS.read_text() == content
    else:
        CUTOFFS.write_text(content)
    print(payload, flush=True)


def excess_upper(t, b, core_values, low, high, p, draws, drawn_values):
    """One-threshold oracle endpoint; p is the design law on the fixed tail."""
    floor = np.maximum(low - t, 0)
    width = np.maximum(high - t, 0) - floor
    if np.any((width > 0) & (p == 0)):
        raise ValueError("Audit design omits windows with unresolved excess")
    scales = np.divide(width, p, out=np.zeros_like(width), where=p > 0)
    radius_scale = float(scales.max())
    limit = b * t + np.maximum(core_values - t, 0).sum() + floor.sum()
    if radius_scale > 0:
        excess = np.maximum(drawn_values - t, 0) - floor[draws]
        marks = excess / (p[draws] * radius_scale)
        assert ((-1e-10 <= marks) & (marks <= 1 + 1e-10)).all()
        limit += radius_scale * kl_upper(float(np.clip(marks, 0, 1).mean()), len(draws), ALPHA)
    return float(min(b, limit))


def audit(marks, budget, t, seed):
    priority, gap, low, high, margin, y, old = marks.T
    ranks = np.argsort(-priority, kind="stable")
    s = budget // 4
    assert 0 < s < budget < len(y)
    core = ranks[:budget - s]
    tail = ranks[budget - s:]
    paid_core = y[core]
    lo, hi = low[tail], high[tail]
    full_width = hi - lo
    cut_width = np.maximum(hi-t, 0) - np.maximum(lo-t, 0)
    direct = float(y[ranks[:budget]].sum())
    oracle = top(y, budget)
    total = float(y.sum())

    def ratio(value, denom):
        return float(value/denom) if denom else 1.

    def purchase(kind, p, draws, primary_t):
        unique_tail, mapping = np.unique(draws, return_inverse=True)
        if len(unique_tail) < s:
            remaining = np.ones(len(tail), dtype=bool)
            remaining[unique_tail] = False
            fill = np.flatnonzero(remaining)[:s-len(unique_tail)]
        else:
            fill = np.empty(0, dtype=int)
        paid_tail = np.r_[unique_tail, fill]
        assert len(paid_tail) == s
        additional = y[tail[paid_tail]]
        draw_values = additional[mapping]
        substitution = hi.copy()
        substitution[paid_tail] = additional
        deterministic = top(np.r_[paid_core, substitution], budget)
        upper = min(deterministic, excess_upper(primary_t, budget, paid_core, lo, hi, p, draws, draw_values))
        obtained = float(paid_core.sum() + additional.sum())
        assert obtained <= oracle + 1e-10
        result = dict(obtained=obtained, actual=ratio(obtained, oracle), retention=ratio(obtained, direct),
                      upper=upper, certificate=min(1., ratio(obtained, upper)), deterministic_upper=deterministic,
                      sampled_unique=len(unique_tail), fill=len(fill))
        if kind == "full_width":
            result["cutoff_upper_on_same_draws"] = min(
                deterministic, excess_upper(t, budget, paid_core, lo, hi, p, draws, draw_values))
            result["cutoff_certificate_on_same_draws"] = min(1., ratio(obtained, result["cutoff_upper_on_same_draws"]))
        if kind == "uniform":
            limit = upper_oracle(len(y), budget, paid_core, draw_values, ALPHA)["upper"]
            result["integral_upper_on_same_draws"] = min(deterministic, limit)
            result["integral_certificate_on_same_draws"] = min(1., ratio(obtained, result["integral_upper_on_same_draws"]))
        paid = np.zeros(len(y), dtype=bool)
        paid[core] = True
        paid[tail[paid_tail]] = True
        multiples = np.bincount(tail[draws], minlength=len(y))
        return result, paid, multiples

    def weighted(kind, width, t_value, offset):
        weight = float(width.sum())
        if weight:
            p = width / weight
            draws = np.random.default_rng(seed+offset).choice(len(tail), size=s, p=p)
        else:
            p = np.zeros(len(tail))
            draws = np.empty(0, dtype=int)
        return purchase(kind, p, draws, t_value)

    cut, cut_paid, cut_draws = weighted("cutoff", cut_width, t, 0)
    full, full_paid, full_draws = weighted("full_width", full_width, 0., 100)
    uniform, uniform_paid, uniform_draws = purchase(
        "uniform", np.full(len(tail), 1/len(tail)),
        np.random.default_rng(seed+200).choice(len(tail), size=s, replace=False), t)
    observed_upper = top(np.r_[paid_core, y[tail]], budget)
    fixed_t_value = float(budget*t + np.maximum(y-t, 0).sum())
    assert abs(oracle-observed_upper) < 1e-10 and fixed_t_value+1e-10 >= oracle
    rankings = {name: ratio(float(y[np.argsort(score, kind="stable")[:budget]].sum()), oracle)
                for name, score in (("legacy_margin", margin), ("mae_gap", gap), ("high", -high), ("held_out_excess", -priority))}
    report = dict(n=len(y), budget=budget, reserve=s, cutoff=t, total=total, oracle=oracle,
                  oracle_total_fraction=ratio(oracle, total), at_least_point_one_separation=0 < oracle <= .9*total,
                  fixed_cutoff_census_upper=fixed_t_value, free_switch_legacy_total=float(old.sum()),
                  free_switch_matched_total=total, positive_windows=int(np.count_nonzero(y > 1e-11)),
                  tail_width=float(full_width.sum()), tail_width_at_cutoff=float(cut_width.sum()),
                  cutoff_measurement=cut, original_width=full, uniform=uniform, direct_priorities=rankings,
                  practical_gate=cut["certificate"] >= .5 and cut["retention"] >= .9,
                  comparative_gate=cut["certificate"] >= full["certificate"]+.05 and cut["actual"] > full["actual"],
                  observed_coverage=cut["upper"]+1e-10 >= oracle)
    saved = np.column_stack((marks, np.isin(np.arange(len(y)),core), cut_draws, cut_paid,
                             full_draws, full_paid, uniform_draws, uniform_paid))
    return report, saved


def run():
    scales = json.loads(SCALE.read_text())
    cutoffs = json.loads(CUTOFFS.read_text())
    result = {}
    for idx, (name, cases, groups) in enumerate(inputs(False)):
        report, ledger = audit(normalized(cases, scales[name]), len(cases)//DIVISORS[name], cutoffs[name], 618420+idx)
        result[name] = dict(**report, eligible_groups=sum(g["windows"] > 0 for g in groups), groups=groups)
        path = RESULTS / f"cutoff_{name}_windows.csv"
        header = (*PUBLIC_COLUMNS, "gain", "legacy_gain", "core", "cutoff_draw", "cutoff_paid", "full_draw",
                  "full_paid", "uniform_draw", "uniform_paid")
        np.savetxt(path, ledger, fmt=["%.17g"]*7+["%d"]*7, delimiter=",", header=",".join(header), comments="")
        print(name, report["oracle_total_fraction"], report["cutoff_measurement"]["certificate"], flush=True)
    (RESULTS / "cutoff_audit.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("fit", "test"))
    args = parser.parse_args()
    (fit if args.action == "fit" else run)()
