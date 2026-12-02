"""Require pilot-source agreement before changing a pairwise-matched audit."""
import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import csv
from hashlib import sha256
import gzip
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from joint_decode_data import read_weather, weather_members
from native_sciospec import forecast, read_member, residual_moment
from native_sciospec_source import fetch_full, fetch_member
from native_triplet import A, BASIS, FIT, FULL_A, MASKS, OLD, PROJECTION, design_cost, forecasts, geometry, regret, sources
from ndbc_deployment import COLUMNS, ROOT, fetch

CONFIG = Path("configs/icml/native_consensus.json")
OUT = Path("results/icml")
OPPOSITE = Path("data/native_sciospec_opposite")
METHODS = ("product", "pooled", "balanced", "robust", "oracle", "conditional")


def project(cost):
    return cost - (cost @ PROJECTION) @ A


def consensus(cost, independent, tol=1e-8):
    """Maximize the smallest pilot improvement while preserving all pair marginals."""
    utility = project(cost)
    width = np.max(np.abs(utility))
    if width < 1e-15:
        return independent, 0., 0., 0.
    utility /= width
    upper = np.column_stack([utility, np.ones(len(utility))])
    equality = np.column_stack([A, np.zeros(len(A))])
    baseline = utility @ independent
    marginal = A @ independent
    target = np.r_[np.zeros(len(independent)), -1.]
    solved = linprog(target, A_eq=equality, b_eq=marginal, A_ub=upper, b_ub=baseline,
                     bounds=(0., None), method="highs-ds",
                     options={"dual_feasibility_tolerance": 1e-9, "primal_feasibility_tolerance": 1e-9})
    if not solved.success:
        raise ArithmeticError(solved.message)
    delta = solved.x[:-1]-independent
    delta -= PROJECTION @ (A @ delta)
    delta /= max(1., np.max(-delta/independent))*(1+1e-11)
    actual = -np.max(utility @ delta)
    if actual < tol:
        delta[:] = 0.
        actual = 0.
    law = independent+delta
    np.testing.assert_array_less(-1e-14, law)
    # Normalize the inequality multiplier so it meets the gain constraint
    # exactly. Correct the normalization-row multiplier to certify the bound.
    mu = np.minimum(0., solved.ineqlin.marginals)
    normalizer = -mu.sum()
    if normalizer < 1-1e-8:
        raise ArithmeticError("Missing feasible robust gain multiplier.")
    mu /= normalizer
    dual = solved.eqlin.marginals/normalizer
    dual[0] -= max(0., np.max(A.T @ dual + utility.T @ mu))
    cap = -(dual @ marginal + mu @ baseline)
    gap = max(0., cap-actual)
    if gap > 2e-6:
        raise ArithmeticError(f"Robust policy normalized objective gap {gap:.3g}.")
    absolute = max(0., actual)*width
    radius = absolute/np.linalg.norm(delta) if np.any(delta) else 0.
    return law, absolute, float(gap), radius


def library(features, residuals):
    prefix = np.concatenate(features)
    scale = prefix.std(axis=0)
    if not np.isfinite(scale).all() or (scale <= 0).any():
        raise ValueError("Pilot features or equal source quota are ill-defined.")
    lengths = [len(x) for x in features]
    bounds = np.r_[0, np.cumsum(lengths)]
    quota = 128 // len(features)
    if min(lengths) < quota:
        raise ValueError("A pilot source cannot supply its frozen neighbor quota.")
    return prefix/scale, scale, np.concatenate(residuals), bounds, quota


def sample_costs(residuals, d, anchor, weights):
    hypothetical = (anchor[:, None] + np.einsum("nki,nio->nko", residuals, d)) @ BASIS.T
    sampled = anchor[:, None, None] + np.einsum(
        "nksi,nsio->nkso", residuals[:, :, MASKS], weights)
    losses, _ = regret(sampled, hypothetical)
    return losses


def plan(features, issued, anchor, moment, pilot):
    d = -2*(issued @ BASIS)/18
    offset = ((issued-anchor[:, :, None])**2).mean(axis=1) @ BASIS
    independent, weights, _ = geometry(d, moment)
    prefix, scale, examples, bounds, quota = pilot
    distance = np.sum((features[:, None, :9]/scale - prefix)**2, axis=2)
    ids = np.argsort(distance, axis=1, kind="stable")[:, :128]
    original = examples[ids]
    original_losses = sample_costs(original, d, offset, weights).mean(axis=1)
    sources = [start+np.argsort(distance[:, start:stop], axis=1, kind="stable")[:, :quota]
               for start, stop in zip(bounds[:-1], bounds[1:])]
    separated = np.concatenate(sources, axis=1)
    source_losses = sample_costs(examples[separated], d, offset, weights)
    source_losses = source_losses.reshape(len(d), len(sources), quota, len(MASKS)).mean(axis=2)
    original_choices = np.stack([design_cost(c,p)[0] for c,p in zip(original_losses, independent)])
    balanced = np.stack([design_cost(c,p)[0] for c,p in zip(source_losses.mean(axis=1), independent)])
    solved = [consensus(c,p) for c,p in zip(source_losses, independent)]
    robust, pilot_gain, gap, radius = map(np.asarray, zip(*solved))
    return d, offset, weights, np.stack([independent, original_choices, balanced, robust]), (
        pilot_gain, gap, radius, original.mean(axis=1)
    )


def score(data, moment, pilot):
    features, issued, anchor, target = data
    n = len(anchor)
    if n <= 0:
        return {}
    sums = {}
    maxima = dict(pair=0., covariance=0., white_noise=0., lp_gap=0.)
    for start in range(0, n, 24):
        part = slice(start, start+24)
        d, offset, weights, law, diagnostics = plan(features[part], issued[part], anchor[part], moment, pilot)
        pilot_gain, gap, radius, mean = diagnostics
        outcome = target[part]
        residual = outcome - anchor[part]
        full_scores = ((outcome[:, :, None]-issued[part])**2).mean(axis=1)
        exact = full_scores @ BASIS
        estimated = offset[:, None] + np.einsum("nsi,nsio->nso", residual[:, MASKS], weights)
        loss, _ = regret(estimated, full_scores)
        regret_values = np.einsum("kns,ns->k", law, loss)
        oracle = np.stack([design_cost(losses, p)[0] for losses, p in zip(loss, law[0])])
        optimum = (oracle*loss).sum()
        conditional_weights = np.stack(
            [np.linalg.solve(moment[np.ix_(ids, ids)], (moment @ d)[:, ids]) for ids in MASKS], axis=1)
        conditional = offset[:, None] + np.einsum("ni,nio->no", mean, d)[:, None] + np.einsum(
            "nsi,nsio->nso", (residual-mean)[:, MASKS], conditional_weights)
        conditional_loss, _ = regret(conditional, full_scores)
        direct = (law[0]*conditional_loss).sum()
        regret_dict = dict(zip(METHODS, [*regret_values, optimum, direct]))
        for name, value in regret_dict.items():
            sums[name] = sums.get(name, 0.) + float(value)
        sums["moved"] = sums.get("moved", 0) + int((pilot_gain > 0).sum())
        sums["pilot_floor_gain"] = sums.get("pilot_floor_gain", 0.) + float(pilot_gain.sum())
        sums["certified_radius"] = sums.get("certified_radius", 0.) + float(radius.sum())
        error = estimated - exact[:, None]
        delta = law[1:] - law[0]
        cov_shift = np.einsum("kns,nso,nsp->knop", delta, error, error)
        noise_shift = np.einsum("kns,nsio,nsio->kn", delta, weights, weights)
        peak = dict(pair=np.max(np.abs(law@FULL_A.T-law[0]@FULL_A.T)),
                    covariance=np.max(np.abs(cov_shift)),
                    white_noise=np.max(np.abs(noise_shift)), lp_gap=gap.max())
        np.testing.assert_array_less(peak["pair"], 2e-12)
        np.testing.assert_array_less(peak["covariance"], 2e-10)
        np.testing.assert_array_less(peak["white_noise"], 2e-10)
        expected = np.einsum("kns,nso->kno", law, estimated)
        np.testing.assert_allclose(expected, np.broadcast_to(exact, expected.shape), atol=1e-11, rtol=1e-10)
        maxima = {key: max(float(value), maxima[key]) for key,value in peak.items()}
    sums = {k: v if k == "moved" else v/n for k,v in sums.items()}
    return {**sums, **{f"max_{k}":v for k,v in maxima.items()}}


def weather_worker(job):
    key, path, fit, old, pilot = job
    with gzip.open(path, "rt", encoding="ascii") as stream:
        schema = stream.readline().split()
    if not set(COLUMNS).issubset(schema):
        return dict(group=key[0], source=f"{key[1]}-{key[2]}", windows=0,
                    sha256=sha256(path.read_bytes()).hexdigest(), exclusion="missing met column")
    record = read_weather(path, *key)
    meta = record.metadata
    count = meta["observed"]
    stat = {}
    if count:
        issued, anchor = forecasts(record, fit, old)
        moment = np.asarray(old["moments"]["covariance"])[:18,:18]
        stat = score((record.features, issued, anchor, record.future[:, :18]), moment, pilot)
    return dict(group=key[0], source=meta["source"], windows=count, sha256=meta["sha256"],
                exclusion="" if count else "no complete window", **stat)


def weather(config):
    original = json.loads(Path("configs/icml/native_triplet.json").read_text())
    for path in (FIT, OLD):
        assert sha256(path.read_bytes()).hexdigest() == original["parent_locks"][path.name]
    old, fit = json.loads(OLD.read_text()), json.loads(FIT.read_text())
    sample = sources(weather_members("pilot"))
    assert [r.metadata for r in sample] == old["pilot"]
    sample = [r for r in sample if len(r.features)]
    if len(sample) != 7:
        raise ValueError("Unexpected nonempty NOAA pilot sources.")
    pilot = library([r.features[:, :9] for r in sample],
                    [r.future[:,:18]-forecasts(r,fit,old)[1] for r in sample])
    keys = config["weather"]
    ROOT.mkdir(exist_ok=True, parents=True)
    with ThreadPoolExecutor(max_workers=6) as pool:
        files = list(pool.map(fetch, keys))
    jobs = [(key, path, fit, old, pilot) for key,path in zip(keys, files, strict=True)]
    with ProcessPoolExecutor(max_workers=4) as pool:
        return list(pool.map(weather_worker, jobs))


def electrode(config, full_archive):
    root = OPPOSITE
    root.mkdir(exist_ok=True, parents=True)
    members, archive = config["electrode"], config["electrode_archive"]
    if full_archive:
        fetch_full(archive, members, root)
    else:
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(lambda item: fetch_member(archive, item, root), members))
    cal = [read_member(m, root=root, ground=9)[0] for m in members if m["role"] == "pilot"]
    moment = np.mean([residual_moment(data, "steady") for data in cal], axis=0)
    scale = np.sqrt(moment.trace()/len(moment))
    moment /= scale**2

    def preparation(data):
        issued, anchor = forecast(data, scale, "steady")
        return data[:, 1:4].reshape(-1, 9)/scale, issued, anchor, data[:, 4:].reshape(-1, 18)/scale

    packets = [preparation(data) for data in cal]
    pilot = library([p[0] for p in packets], [p[-1]-p[-2] for p in packets])
    rows = []
    for m in members:
        if m["role"] == "test":
            data, meta = read_member(m, root=root, ground=9, allow_empty=True)
            scored = score(preparation(data), moment, pilot) if len(data) else {}
            rows.append(dict(group=str(meta["diameter_mm"]), source=meta["source"], windows=len(data),
                             sha256=meta["sha256"], exclusion="" if len(data) else "no complete window", **scored))
    return rows


def summarize(rows, domain):
    data = [row for row in rows if int(row["windows"])]
    groups = sorted({row["group"] for row in data})
    values = [np.array([[float(row[key]) for key in METHODS] for row in data if row["group"]==g])
              for g in groups]
    pooled = np.stack([v.mean(axis=0) for v in values])
    total = pooled.mean(axis=0)
    robust = METHODS.index("robust")
    rng = np.random.default_rng(69559)
    if domain == "weather":
        draws = pooled[rng.integers(len(groups), size=(50000, len(groups)))].mean(axis=1)
    else:
        draws = np.mean([v[rng.integers(len(v), size=(50000, len(v)))].mean(axis=1) for v in values], axis=0)
    paired = {}
    for against in ("product","pooled","balanced"):
        i = METHODS.index(against)
        ci = np.quantile(draws[:, robust]/draws[:, i], [.025, .975])
        paired[against] = dict(ratio=float(total[robust]/total[i]), interval=ci.tolist(),
                               groups_improved=int((pooled[:,robust] < pooled[:,i]).sum()))
    mean_rule = {}
    for name in ("pooled", "balanced"):
        i = METHODS.index(name)
        ci = np.quantile(draws[:, i]/draws[:, 0], [.025, .975])
        mean_rule[name] = dict(ratio=float(total[i]/total[0]), interval=ci.tolist(),
                               groups_improved=int((pooled[:, i] < pooled[:, 0]).sum()))
    supported = len(groups)>=6 if domain=="weather" else len(data)==8
    for name in ("product","balanced"):
        supported = supported and paired[name]["ratio"] <= .99 and paired[name]["interval"][-1] < 1.
    count = sum(int(row["windows"]) for row in data)
    result = {
        "domain":domain, "scheduled":len(rows), "eligible":len(data), "groups":len(groups), "windows":count,
        "regret":dict(zip(METHODS,total.tolist())), "paired_robust":paired,
        "secondary_mean_rules_to_product":mean_rule,
        "primary_criterion_met":bool(supported), "moved_windows":sum(int(row["moved"]) for row in data),
        "mean_certified_radius_across_windows":float(sum(
            float(row["certified_radius"])*int(row["windows"]) for row in data)/count),
        "group_robust_to_product":dict(zip(groups,(pooled[:,robust]/pooled[:,0]).tolist())),
        "numerical_checks":{k:max(float(row[k]) for row in data) for k in data[0] if k.startswith("max_")},
        "exclusions":{row["source"]:row["exclusion"] for row in rows if not int(row["windows"])},
    }
    target = OUT/f"native_consensus_{domain}.json"
    payload = json.dumps(result, indent=2, allow_nan=False)+"\n"
    target.write_text(payload)
    print(payload, end="", flush=True)


def controls():
    from itertools import product
    x = np.asarray(list(product((-1, 0, 1), repeat=3)))
    a = np.prod(x, axis=1).astype(float)
    b = np.prod(np.where(x == 0, -2., 1.), axis=1)
    a /= np.linalg.norm(a)
    b /= np.linalg.norm(b)
    for v in (a,b):
        np.testing.assert_allclose(project(v), v, atol=1e-12)
    independent = np.full(len(a), 1/len(a))
    blocked, gain, _, r = consensus(np.stack([a,-a])+2., independent)
    np.testing.assert_array_equal(blocked, independent)
    assert gain == r == 0.
    scenarios = np.stack([a+b,a-b])+2.
    chosen, gain, gap, radius = consensus(scenarios, independent)
    assert gain > 0 and gap < 1e-8
    # The closest point on this segment is a, with distance exactly one.
    # A short step along -a attains the bound and remains in the simplex.
    along = -.01*a
    feasible = independent+along
    np.testing.assert_array_less(0., feasible)
    exact_radius = -np.max(scenarios @ along)/np.linalg.norm(along)
    np.testing.assert_allclose(exact_radius, 1., atol=1e-12)
    assert radius <= exact_radius+1e-8
    # At the threshold the expansion contains zero even though both
    # unexpanded scenarios admit a shared strict improvement.
    np.testing.assert_allclose(project(scenarios.mean(axis=0))-a, 0., atol=1e-12)
    np.testing.assert_allclose(FULL_A @ (chosen-independent), 0., atol=1e-12)
    result = {"exact_superlevel_boundary":float(exact_radius), "opposed_scenarios_robust_gain":0.,
              "agreeing_scenarios_feasible_gain":gain,"agreeing_optimality_gap":gap,
              "chosen_policy_certified_radius":radius}
    payload = json.dumps(result, indent=2, allow_nan=False)+"\n"
    (OUT/"native_consensus_controls.json").write_text(payload)
    print(payload, end="")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("weather","electrode","controls","stats"))
    parser.add_argument("--full-archive", action="store_true")
    args = parser.parse_args()
    if args.stage == "controls":
        controls()
    elif args.stage == "stats":
        for domain in ("weather","electrode"):
            with (OUT/f"native_consensus_{domain}_files.csv").open() as stream:
                summarize(list(csv.DictReader(stream)), domain)
    else:
        config = json.loads(CONFIG.read_text())
        rows = weather(config) if args.stage=="weather" else electrode(config, args.full_archive)
        with (OUT/f"native_consensus_{args.stage}_files.csv").open("w", newline="") as stream:
            fields = list(dict.fromkeys(key for row in rows for key in row))
            writer = csv.DictWriter(stream, fields, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        summarize(rows, args.stage)
