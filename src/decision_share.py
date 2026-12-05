"""Certify a fraction of the best available MAE correction before buying a full panel."""
import argparse
import csv
import gzip
import json
from hashlib import sha256
from itertools import combinations
from pathlib import Path

import numpy as np

from cutoff_audit import visible_choice
from joint_decode_data import read_weather
from native_triplet import FIT, OLD, forecast, restricted
from ndbc_deployment import COLUMNS, ROOT as WEATHER_DATA, fetch

CONFIG = Path("configs/icml")
RESULTS = Path("results/icml")
RULES = ("share", "exact", "separate", "whole", "direct")
SHARE = .90


def share_terms(forecasts, provisional, rho):
    """Sharp worst contribution of each unread scalar, indexed by action j and witness k."""
    incumbent = forecasts[:, provisional]
    distance = abs(forecasts[:, :, None] - forecasts[:, None, :])
    from_incumbent = abs(forecasts - incumbent[:, None])
    at_incumbent = rho * from_incumbent[:, None, :] - from_incumbent[:, :, None]
    at_witness = (1-rho) * from_incumbent[:, None, :] - distance
    return np.minimum(at_incumbent, at_witness)


def certificate(known, forecasts, provisional, mode):
    """Use only losses already paid for and the issued forecasts at still-unread positions."""
    if not len(forecasts):
        return int(known.argmin())
    rho = 1. if mode in ("whole", "exact") else SHARE
    gain = known[provisional] - known
    measured = gain[:, None] - rho * gain[None, :]
    if mode == "separate":
        radii = abs(forecasts - forecasts[:, provisional, None]).sum(axis=0)
        low, high = gain-radii, gain+radii
        lower = low[:, None] - rho * high[None, :]
        np.fill_diagonal(lower, (1-rho)*low)
        exact = certificate(known, forecasts, provisional, "exact")
        if exact >= 0:
            lower[exact] = np.maximum(lower[exact], 0)
    else:
        lower = measured + share_terms(forecasts, provisional, rho).sum(axis=0)
    safe = np.flatnonzero(lower.min(axis=1) >= 0)
    return int(safe[0]) if len(safe) else -1


def buy(visible, hidden_predictions, provisional, ranks, budget, mode, reveal):
    """The single callback releases one scalar and records its price."""
    n, m, _ = hidden_predictions.shape
    selected = provisional.copy()
    depth = np.zeros(n, int)
    resolved = np.zeros(n, bool)
    cash = budget*m
    for i in ranks:
        if cash == 0:
            break
        predictions = hidden_predictions[i]
        known = visible[i].copy()
        for k in range(m+1):
            if mode == "direct" or (mode == "whole" and 0 < k < m):
                winner = int(known.argmin()) if k == m else -1
            else:
                winner = certificate(known, predictions[k:], provisional[i], mode)
            if winner >= 0:
                selected[i] = winner
                resolved[i] = True
                break
            if cash == 0:
                break
            known += abs(reveal(i, k) - predictions[k])
            depth[i] += 1
            cash -= 1
    return depth, selected, resolved


def hindsight_prices(visible, issued, actual, provisional):
    """Minimum certificate size over every subset, using outcomes only after the purchases."""
    n, m, _ = issued.shape
    price = np.full((n, 2), m, int)
    for start in range(0, n, 256):
        end = min(start+256, n)
        f, p = issued[start:end], provisional[start:end]
        rows = np.arange(end-start)
        fp = f[rows, :, p]
        dist = abs(f - fp[:, :, None])
        pair = abs(f[:, :, :, None] - f[:, :, None, :])
        g = visible[start:end][rows, p][:, None] - visible[start:end]
        losses = abs(f - actual[start:end, :, None])
        gain = abs(fp - actual[start:end])[:, :, None] - losses
        for col, rho in enumerate((SHARE, 1.)):
            floor = np.minimum(rho*dist[:, :, None, :] - dist[:, :, :, None],
                               (1-rho)*dist[:, :, None, :] - pair)
            visible_margin = g[:, :, None] - rho*g[:, None, :]
            budget_price = price[start:end, col]
            for k in range(m):
                for group in combinations(range(m), k):
                    seen = np.zeros(m, bool)
                    seen[list(group)] = True
                    observed = gain[:, seen].sum(1)
                    lower = (visible_margin + observed[:, :, None] - rho*observed[:, None, :]
                             + floor[:, ~seen].sum(1))
                    safe = (lower.min(axis=2) >= 0).any(axis=1)
                    budget_price[safe] = np.minimum(budget_price[safe], k)
    return price


def weather(manifest):
    WEATHER_DATA.mkdir(parents=True, exist_ok=True)
    fit, old = [json.loads(path.read_text()) for path in (FIT, OLD)]
    public, at_choice, paid, at_later, units = [], [], [], [], []
    meta = []
    for row in json.loads((CONFIG / manifest).read_text()):
        key = row["key"]
        path = fetch(key)
        if sha256(path.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError(f"Publisher revision differs for {key}")
        with gzip.open(path, "rt", encoding="ascii") as stream:
            has_columns = set(COLUMNS).issubset(stream.readline().split())
        record = read_weather(path, *key) if has_columns else None
        n = len(record.features) if record else 0
        meta.append(dict(station=key[1], windows=n, exclusion="" if n else
                         ("no complete window" if has_columns else "missing meteorological column")))
        if not n:
            continue
        f = np.stack((record.persistence, forecast(restricted(record), fit["reduced_model"]),
                      forecast(record, old["model"])), axis=2)
        public.append(abs(f[:, :12] - record.future[:, :12, None]))
        at_choice.append(f[:, 12:18])
        paid.append(record.future[:, 12:18])
        at_later.append(((f[:, 18:] - record.future[:, 18:, None])**2).mean(axis=1))
        units.extend([key[1]]*n)
    return (*map(np.concatenate, (public, at_choice, paid, at_later)), np.array(units), meta)


def simulation(name, idx):
    from forecast_followthrough import CHOICE, FUTURE, later_losses, prepare
    assets = json.loads((CONFIG/"forecast_followthrough_assets.json").read_text())
    for fname, digest in assets.items():
        if sha256(Path(fname).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Frozen model changed: {fname}")
    cfg = json.loads(Path("configs/selected.json").read_text())[name]
    data, extra, hidden, initial, future, _, _, _ = prepare(name, cfg, 3810000, 1024, 915300+idx)
    common = np.where(data["mask"][:, 1, CHOICE])[1].reshape(len(extra), 4)
    f = initial[:, :, 0].transpose(0, 2, 1).astype(float)
    z = data["noisy"][:, CHOICE].astype(float)
    rows = np.arange(len(f))[:, None]
    visible = abs(f[rows, common] - z[rows, common, None])
    loss = later_losses(data["x"][:, FUTURE], hidden, future)
    return visible, f[rows, extra], z[rows, extra], loss, data['ids'], []


def future_interval(name, unit, primary, reference, seed):
    rng = np.random.default_rng(seed)
    paired = np.column_stack((primary, reference))
    if name == "weather":
        group = np.unique(unit, return_inverse=True)[1]
        sums = np.stack([np.bincount(group, weights=col) for col in paired.T], axis=1)
        idx = rng.integers(len(sums), size=(20000, len(sums)))
        totals = sums[idx].sum(axis=1)
    else:
        strata = 4*(np.arange(len(unit)) >= len(unit)//2) + unit % 4
        totals = np.zeros((20000, 2))
        for g in np.unique(strata):
            pool = paired[strata == g]
            for start in range(0, 20000, 1000):
                idx = rng.integers(len(pool), size=(1000, len(pool)))
                totals[start:start+1000] += pool[idx].sum(axis=1)
    return np.quantile(1-totals[:, 0]/totals[:, 1], [.05/6, 1-.05/6]).tolist()


def evaluate(name, idx, data, save=True):
    visible_error, f, values, future, unit, meta = data
    n, m, _ = f.shape
    q = visible_error.shape[1]+m
    p, priority, _, visible = visible_choice(visible_error, 3 if name == "weather" else 1, q)
    ranks = np.argsort(-priority, kind="stable")
    b = n//32 if name == "weather" else n//4
    order = np.argsort(-np.ptp(f, axis=2), axis=1, kind="stable")
    f = np.take_along_axis(f, order[:, :, None], axis=1)
    values = np.take_along_axis(values, order, axis=1)
    policies = {}
    for mode in RULES:
        charged = np.zeros(n, int)
        def reveal(i, k):
            assert charged[i] == k
            charged[i] += 1
            return values[i, k]
        depth, action, resolved = buy(visible, f, p, ranks, b, mode, reveal)
        assert np.array_equal(charged, depth) and depth.sum() <= m*b
        policies[mode] = depth, action, resolved

    # The following census and hindsight diagnostics are inaccessible to the purchase loop.
    final = (visible + abs(f - values[:, :, None]).sum(axis=1))/q
    rows = np.arange(n)
    gain = final[rows, p, None] - final
    optimum = gain.max(axis=1)
    prices = hindsight_prices(visible, f, values, p)
    report = dict(windows=n, scalar_budget=b*m, primary_ranks=b, hidden_scalars=m,
                  full_panel_ranked_gain=float(optimum[ranks[:b]].sum()),
                  all_window_gain=float(optimum.sum()), future_fixed=future.mean(0).tolist(),
                  future_provisional=float(future[rows,p].mean()),
                  hindsight_price_on_primary_ranks=prices[ranks[:b]].mean(0).tolist())
    if meta:
        report["station_records"] = meta
    else:
        report["fixed_model_from_previous_calibration"] = json.loads(
            (RESULTS/"forecast_followthrough.json").read_text())[name]["fixed_candidate"]
    for mode, (depth, action, resolved) in policies.items():
        selected_gain = gain[rows, action]
        target = SHARE if mode in ("share", "separate") else 1.
        assert np.all(selected_gain[resolved]+1e-11 >= target*optimum[resolved])
        assert np.all(resolved[ranks[:b]])
        report[mode] = dict(spent=int(depth.sum()), certified_decisions=int(resolved.sum()),
                            first_b_cost=float(depth[ranks[:b]].mean()),
                            changes=int(np.sum(action != p)), current_gain=float(selected_gain.sum()),
                            future_mse=float(future[rows, action].mean()))
    diff = 1-report["share"]["first_b_cost"]/report["exact"]["first_b_cost"]
    reference = report["whole"]["current_gain"]
    improve = 1-report["share"]["future_mse"]/report["whole"]["future_mse"]
    interval = future_interval(name, unit, future[rows, policies["share"][1]],
                               future[rows, policies["whole"][1]], 915400+idx)
    report.update(cost_reduction=diff, first_b_cheaper=float(np.mean(
        policies["share"][0][ranks[:b]] < policies["exact"][0][ranks[:b]])),
        retention=report["share"]["current_gain"]/reference if reference else None,
        later_reduction=improve, later_interval=interval,
        passes_cost=bool(diff >= .10 and report["share"]["current_gain"] >= .9*reference),
        passes_future=bool(improve >= .02 and interval[0] > 0))
    if save:
        with (RESULTS/f"decision_share_{name}.csv").open("w", newline="") as f_out:
            writer = csv.writer(f_out, lineterminator="\n")
            writer.writerow(["group","priority","provisional","price_share","price_exact"]+
                [f"{metric}_{j}" for metric in ("gain","future_mse") for j in range(3)]+
                [f"{mode}_{metric}" for mode in RULES for metric in ("depth","action","resolved")])
            for i in rows:
                writer.writerow([unit[i],priority[i],p[i],*prices[i],*gain[i],*future[i]]+
                                [int(v[i]) for policy in policies.values() for v in policy])
        (RESULTS/f"decision_share_{name}.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(name,{k:report[k] for k in ("windows","cost_reduction","retention","later_reduction","later_interval",
                                      "hindsight_price_on_primary_ranks","passes_cost","passes_future")},flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("domain",choices=("pilot","weather","burgers","reaction"))
    args = parser.parse_args()
    if args.domain in ("weather","pilot"):
        pilot = args.domain == "pilot"
        evaluate("weather",0,weather("scalar_weather.json" if pilot else "decision_share_weather.json"),not pilot)
    else:
        index = ("burgers","reaction").index(args.domain)
        evaluate(args.domain,index+1,simulation(args.domain,index))
