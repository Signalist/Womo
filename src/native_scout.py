"""Evaluate one sequential scout before covariance-preserving forecast audit readouts."""
import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import csv
import gzip
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from joint_decode_data import read_weather
from native_report_physical import LOCK as GAS_LOCK, prepare as prepare_gas
from native_risk import solve_capped
from native_triplet import (
    A, BASIS, FIT, FLOOR, OLD, floored, forecasts, moment_constraints, prepare_pilot, regret,
)
from ndbc_deployment import COLUMNS, ROOT, fetch
from twin_native_noise import ARCHIVE, FIT as GAS_FIT, development, digest, members, series
from native_exchange_physical import REDUCED

LOCK = Path("configs/icml/native_scout.json")
OUT = Path("results/icml")
SPLITS = (1, 1, 2, 2)
GROUPS = tuple(part.T for part in np.split(np.arange(18).reshape(6, 3), [1, 2, 4]))
CHOICES = np.asarray(list(product(range(3), repeat=4)))
MASKS = np.column_stack([ids[CHOICES[:, g]] for g, ids in enumerate(GROUPS)])
SIZE = len(MASKS)
TAIL = len(MASKS)//len(GROUPS[0])
JOINT = moment_constraints((3, 3, 3, 3))
JOINT_PROJECTION = np.linalg.pinv(JOINT)
METHODS = ("independent", "static_conditional", "static_joint", "adaptive", "oracle")


def acquisition(coefs, moment):
    energy = []
    for group in GROUPS:
        energy.append(np.column_stack([
            np.einsum("nio,ij,njo->n", coefs[:, ids], moment[np.ix_(ids, ids)], coefs[:, ids])
            for ids in group
        ]))
    marginals = np.asarray([[floored(group, FLOOR) for group in window]
                            for window in np.stack(energy, axis=1)])
    local = marginals[:, np.arange(len(GROUPS)), CHOICES]
    inclusion = np.repeat(local, SPLITS, axis=2)
    return marginals, local.prod(axis=-1), coefs[:, MASKS]/inclusion[..., None], inclusion


def nearest(features, pilot):
    prefix, scale, residuals = pilot
    distance = np.sum((features[:, None, :9]/scale-prefix)**2, axis=2)
    neighbors = np.argsort(distance, axis=1, kind="stable")[:, :128]
    return residuals[neighbors]


def costs(draws, coefs, offset, masks, weights):
    exact = (offset[:, None]+np.einsum("nki,nio->nko", draws, coefs)) @ BASIS.T
    sampled = offset[:, None, None]+np.einsum("nksi,nsio->nkso", draws[:, :, masks], weights)
    loss, _ = regret(sampled, exact)
    return loss.mean(axis=1)


def conditional_cost(draws, coefs, offset, weights, moment, choice, scout):
    """Use only the retained first-group scalar to build the tail objective."""
    delta = scout[:, None]-draws[:, :, choice]
    corrected = draws+delta[..., None]*(moment[:, choice]/moment[choice, choice])
    selection = slice(choice*TAIL, (choice+1)*TAIL)
    np.testing.assert_allclose(corrected[..., choice], scout[:, None]+np.zeros_like(delta), atol=5e-13, rtol=1e-12)
    return costs(corrected, coefs, offset, MASKS[selection], weights[:, selection])


def tail_design(tail_costs, reference, first, cap):
    answers = [[solve_capped(cost, base, cap) for cost,base in zip(row, reference)]
               for row in tail_costs]
    law = np.stack([[entry[0] for entry in block] for block in answers], axis=1)
    gap = max(entry[1] for block in answers for entry in block)
    np.testing.assert_allclose(law @ A.T, (reference@A.T)[:, None]+np.zeros_like(law@A.T), atol=2e-12, rtol=0.)
    return (first[..., None]*law).reshape(len(reference), SIZE), gap


def design(features, issued, anchor, scout_residual, moment, pilot, cap):
    coefs = -2*(issued@BASIS)/18.
    offset = ((issued-anchor[..., None])**2).mean(axis=1)@BASIS
    marginals, reference, weights, inclusion = acquisition(coefs, moment)
    tail = reference.reshape(-1, 3, TAIL)[:, 0]/marginals[:, 0, 0, None]
    draws = nearest(features, pilot)
    static_cost = costs(draws, coefs, offset, MASKS, weights)
    first = marginals[:, 0]
    static_cond, gap_cond = tail_design(static_cost.reshape(-1, 3, TAIL).transpose(1,0,2), tail, first, cap)
    joint_solved = [solve_capped(cost, p, cap, constraints=JOINT, projection=JOINT_PROJECTION)
                    for cost,p in zip(static_cost, reference)]
    static_joint, joint_gaps = map(np.asarray, zip(*joint_solved))
    adaptive_cost = [conditional_cost(draws, coefs, offset, weights, moment, choice, scout_residual[:, choice])
                     for choice in range(3)]
    adaptive, gap_adaptive = tail_design(adaptive_cost, tail, first, cap)
    laws = np.stack([reference, static_cond, static_joint, adaptive])
    static_loss = np.einsum("kns,ns->kn", laws[:3], static_cost)
    np.testing.assert_array_less(static_loss[2]-static_loss[1], 1e-9)
    return offset, reference, first, tail, weights, inclusion, laws, max(gap_cond, joint_gaps.max(), gap_adaptive)


def score(features, issued, anchor, target, moment, pilot, cap):
    totals, peaks = {}, {}
    for start in range(0, len(target), 24):
        part = slice(start, start+24)
        # Exact replay integrates the three possible first choices. Each corresponding program
        # sees its own scalar only, and none sees the remaining targets before choosing a law.
        scout = target[part, :3]-anchor[part, :3]
        offset, reference, first, tail, weights, inclusion, laws, gap = design(
            features[part], issued[part], anchor[part], scout, moment, pilot, cap)
        residual = target[part]-anchor[part]
        full = ((target[part,:,None]-issued[part])**2).mean(axis=1)
        estimated = offset[:, None]+np.einsum("nsi,nsio->nso", residual[:, MASKS], weights)
        adjusted = (target[part][:, MASKS, None]-issued[part][:, MASKS])**2
        adjusted -= (anchor[part][:, MASKS, None]-issued[part][:, MASKS])**2
        direct = offset[:, None]+(adjusted/inclusion[..., None]).sum(axis=2)@BASIS/18.
        np.testing.assert_allclose(direct, estimated, atol=5e-12, rtol=1e-10)
        realized, _ = regret(estimated, full)
        oracle, oracle_gap = tail_design(realized.reshape(-1,3,TAIL).transpose(1,0,2), tail, first, cap)
        laws = np.concatenate([laws, oracle[None]])
        values = np.einsum("kns,ns->kn", laws, realized)
        np.testing.assert_array_less(values[-1]-values[-2], 1e-9)
        np.testing.assert_array_less(values[1:]-cap*values[:1], 2e-12)

        change = laws[1:]-reference
        pair_shift = np.max(np.abs(change@JOINT.T))
        exact = full@BASIS
        error = estimated-exact[:, None]
        bias = np.max(np.abs(np.einsum("kns,nso->kno", laws, estimated)-exact))
        covariance = np.max(np.abs(np.einsum("kns,nso,nsp->knop", change, error, error)))
        noise = np.max(np.abs(np.einsum("kns,nsio,nsio->kn", change, weights, weights)))
        multiplier = np.max(laws/reference)
        np.testing.assert_array_less(-1e-12, laws)
        np.testing.assert_array_less([pair_shift, bias, covariance, noise], [2e-12,2e-11,2e-10,2e-10])
        np.testing.assert_array_less(multiplier, cap+1e-10)

        current = dict(zip(METHODS, values.sum(axis=1)))
        current.update(worse_adaptive=np.count_nonzero(values[3]>values[0]+1e-14),
                       scout_law_change=np.count_nonzero(np.max(np.abs(laws[3]-laws[1]), axis=1)>1e-8))
        for key, value in current.items():
            totals[key] = totals.get(key, 0.)+float(value)
        checks = dict(pair=pair_shift, bias=bias, covariance=covariance, white_noise=noise,
                      cap=multiplier, gap=max(gap,oracle_gap), scorer=np.max(np.abs(direct-estimated)))
        for key, value in checks.items():
            peaks[key] = max(peaks.get(key, 0.), float(value))
    return {**{key:value/len(target) for key,value in totals.items()},
            **{f"max_{key}":value for key,value in peaks.items()}}


def station(job):
    key, path, fit, old, pilot, cap = job
    row = dict(group=key[0], source=f"{key[1]}-{key[2]}", sha256=sha256(path.read_bytes()).hexdigest(),
               windows=0, exclusion="")
    with gzip.open(path, "rt", encoding="ascii") as stream:
        if not set(COLUMNS).issubset(stream.readline().split()):
            return {**row, "exclusion":"missing meteorological column"}
    record = read_weather(path, *key)
    if not len(record.features):
        return {**row, "exclusion":"no complete window"}
    issued, anchor = forecasts(record, fit, old)
    moment = np.asarray(old["moments"]["covariance"])[:18,:18]
    return {**row, "windows":len(record.features),
            **score(record.features, issued, anchor, record.future[:,:18], moment, pilot, cap)}


def weather(config):
    fit, old = [json.loads(path.read_text()) for path in (FIT,OLD)]
    pilot = prepare_pilot(fit,old)
    ROOT.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=6) as pool:
        paths = list(pool.map(fetch, config["weather"]))
    tasks = [(key,path,fit,old,pilot,config["cap"]) for key,path in zip(config["weather"],paths,strict=True)]
    with ProcessPoolExecutor(max_workers=4) as pool:
        return list(pool.map(station, tasks))


def gas_worker(job):
    board, group, member, full, reduced, ids, moment, pilot, cap = job
    with ZipFile(ARCHIVE) as archive:
        raw, _ = series(archive, member)
    row = dict(board=board, group=group, source=Path(member).name, sha256=full["archive_sha256"],
               windows=len(raw), exclusion="")
    if not len(raw):
        return {**row, "exclusion":"no complete window"}
    return {**row, **score(*prepare_gas(raw,full,reduced,ids), moment,pilot,cap)}


def gas(config):
    previous = json.loads(GAS_LOCK.read_text())
    full, reduced = [json.loads(path.read_text()) for path in (GAS_FIT,REDUCED)]
    assert digest(ARCHIVE)==full["archive_sha256"]
    ids = config["gas_coordinates"]
    moment = np.asarray(full["moments"]["covariance"])[np.ix_(ids,ids)]
    with ZipFile(ARCHIVE) as archive:
        manifest = members(archive)
        raw, _ = development(archive, manifest, previous["calibration_board"])
    data = [prepare_gas(r,full,reduced,ids) for r in raw]
    prefix = np.concatenate([f[:,:9] for f,_,_,_ in data])
    scale = prefix.std(axis=0)
    residuals = np.concatenate([target-anchor for _,_,anchor,target in data])
    pilot = prefix/scale, scale, residuals
    tasks = [(board,group,member,full,reduced,ids,moment,pilot,config["cap"])
             for (board,group,_),member in sorted(manifest.items()) if board in previous["test_boards"]]
    with ProcessPoolExecutor(max_workers=4) as pool:
        return list(pool.map(gas_worker, tasks))


def outputs(domain):
    return OUT/f"native_scout_{domain}.json", OUT/f"native_scout_{domain}_files.csv"


def write(path, data):
    content = json.dumps(data,indent=2,allow_nan=False)+"\n"
    path.write_text(content)
    print(content,end="",flush=True)


def summarize(rows, domain, config):
    valid = [row for row in rows if int(row["windows"])]
    groups = sorted({row["group"] for row in valid})
    keys = [*METHODS, "worse_adaptive", "scout_law_change"]
    source_columns = {name:i for i,name in enumerate(keys)}

    def average(collection):
        return np.mean([[float(row[key]) for key in keys] for row in collection],axis=0)

    grouped = {group:[row for row in valid if row["group"]==group] for group in groups}
    if domain == "physical":
        pooled = np.stack([np.mean([average([row for row in values if int(row["board"])==b])
                                    for b in (3,4,5)],axis=0) for values in grouped.values()])
    else:
        pooled = np.stack([average(values) for values in grouped.values()])
    rng = np.random.default_rng(config["bootstrap_seed"])
    sampled = pooled[rng.integers(len(groups),size=(50_000,len(groups)))].mean(axis=1)
    means = dict(zip(keys, pooled.mean(axis=0).tolist()))
    comparisons = {}
    idx = source_columns["adaptive"]
    for name in METHODS[:3]:
        col = source_columns[name]
        ratios = sampled[:,idx]/sampled[:,col]
        comparisons[name] = dict(ratio=means["adaptive"]/means[name],
                                 interval=np.quantile(ratios,[.025,.975]).tolist(),
                                 groups_improved=int(np.count_nonzero(pooled[:,idx]<pooled[:,col])))
    eligible = len(groups)==40 if domain=="physical" else len(groups)>=6
    limits = dict(independent=.995, static_conditional=.998, static_joint=.998)
    primary = eligible and all(comparisons[k]["ratio"]<=limit and comparisons[k]["interval"][1]<1.
                               for k,limit in limits.items())
    checks = {key:max(float(row[key]) for row in valid) for key in valid[0] if key.startswith("max_")}
    write(outputs(domain)[0],dict(domain=domain, cap=config["cap"], scheduled=len(rows),
         eligible=len(valid), clusters=len(groups), windows=sum(int(row["windows"]) for row in valid),
         pooled=means, adaptive_to=comparisons, primary_criterion_met=primary, checks=checks,
         exclusions={row["source"]:row["exclusion"] for row in rows if not int(row["windows"])}))


def controls():
    # On eight coordinates the forecasts -2 and +2 have an MSE gap equal to the target sum.
    binary = np.asarray(list(product((-1,1),repeat=4)))
    q = np.full(len(binary), 1/len(binary))
    parity = binary[:,1:].prod(axis=1)
    laws, losses = [], []
    for sign in (-1.,1.):
        wanted = 2.+sign*binary[:,1:].sum(axis=1)
        first = np.full((1,2), sign/2.)
        tail = (2.-sign)/6.+np.tile(sign*np.array([-1.,1.])/2.,(3,1))
        target = np.concatenate([first,tail])
        full = ((target[...,None]-np.array([-2.,2.]))**2).mean(axis=(0,1))
        assert np.isclose(full[0]-full[1],2.)
        estimates = 2.*target[np.arange(4),(binary>0).astype(int)].sum(axis=1)
        np.testing.assert_allclose(wanted,estimates,atol=1e-14,rtol=0.)
        losses.append(np.where(estimates<0.,full[0]-full[1],0.))
        laws.append(q*(1.-.25*(-sign)**3*parity))
    losses, laws = np.asarray(losses), np.asarray(laws)
    equality = moment_constraints((2,2,2,2))
    np.testing.assert_allclose(laws@equality.T, np.broadcast_to(q@equality.T,(2,len(equality))),atol=1e-14)
    fixed, gap = solve_capped(losses.mean(axis=0),q,1.25,constraints=equality,projection=np.linalg.pinv(equality))
    static = fixed@losses.mean(axis=0)
    adaptive = np.mean((laws*losses).sum(axis=1))
    np.testing.assert_allclose([static,adaptive],[.25,.1875],atol=1e-14)
    assert np.max(laws/q)==1.25

    rng = np.random.default_rng(67227)
    target = rng.normal(size=(2,18))
    features, issued, anchor = rng.normal(size=(2,9)),rng.normal(size=(2,18,3)),np.zeros((2,18))
    pilot = rng.normal(size=(168,9)),np.ones(9),rng.normal(size=(168,18))
    moment = np.eye(18)+np.full((18,18),.3)
    old = design(features,issued,anchor,target[:,:3],moment,pilot,1.25)[-2]
    hidden_changed = target.copy()
    hidden_changed[:,3:] = rng.normal(size=(2,15))
    hidden = design(features,issued,anchor,hidden_changed[:,:3],moment,pilot,1.25)[-2]
    np.testing.assert_array_equal(old,hidden)
    other_choices_changed = target.copy()
    other_choices_changed[:,1:3] += 9.
    partial = design(features,issued,anchor,other_choices_changed[:,:3],moment,pilot,1.25)[-2]
    np.testing.assert_array_equal(old[3,:,:TAIL],partial[3,:,:TAIL])
    write(OUT/"native_scout_controls.json",dict(toy_static_regret=static,toy_adaptive_regret=adaptive,
          toy_max_ratio=np.max(laws/q),toy_static_lp_gap=gap,
          held_back_values_change_plan=False,other_first_options_change_branch=False))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task",choices=("controls","weather","physical","stats"))
    task = p.parse_args().task
    config = json.loads(LOCK.read_text())
    if task=="controls":
        controls()
        return
    if task=="stats":
        for domain in ("weather","physical"):
            with outputs(domain)[1].open() as stream:
                summarize(list(csv.DictReader(stream)),domain,config)
        return
    for name, expected in config["parent_locks"].items():
        assert sha256((Path("configs/icml")/name).read_bytes()).hexdigest()==expected, name
    rows = weather(config) if task=="weather" else gas(config)
    with outputs(task)[1].open("w",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=list(dict.fromkeys(key for row in rows for key in row)),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    summarize(rows,task,config)


if __name__=="__main__":
    main()
