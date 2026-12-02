"""Lock and grade inlet placements on mapped aquifer sections at two sites."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from aquifer_sources import CACHE, MANIFEST, decode
from saigup_inlet import ROOT, fixed_flux, fixed_head, service
from saigup_layout_transfer import DOUBLE, FREE, PRIMARY, SINGLE, LocalScore, flow, write_rows
from spe10_commission import M, SEGMENTS, TEST, TRAIN, assemble_plate, choose, inputs_for, table
from spe10_commission_ablation import grade


def plates(origin_divisor=2):
    for entry in json.loads(MANIFEST.read_text()):
        site, name = entry["site"], entry["file"]
        raw = (CACHE / (site + "-" + name)).read_bytes()
        assert sha256(raw).hexdigest() == entry["sha256"]
        k, pitch, _ = decode(raw)
        assert list(k.shape) == entry["shape"] and pitch == entry["pitch_m"]
        y, x = (np.array(k.shape) - [16, M]) // origin_divisor
        tile = k[y:y + 16, x:x + M]
        assert tile.shape == (16, M) and np.isfinite(tile).all() and tile.min() > 0
        gx = 2 / (1 / tile[:, :-1] + 1 / tile[:, 1:])
        gy = 2 / (1 / tile[:-1] + 1 / tile[1:])
        yield site, name, gx, gy


def lock(out):
    plans = []
    rng = np.random.default_rng(731)
    for site, name, gx, gy in plates():
        all_terms, sparse_terms = [], []
        survey_cost = 0
        rules = {}
        for banks, seg in zip(TRAIN, rng.permutation(np.repeat(range(3), 8)), strict=True):
            net = assemble_plate(gx, gy, banks)
            p, q = flow(net)
            score = LocalScore(q, p / net[-1], PRIMARY)
            terms = table(score, range(M - 1))
            all_terms.append(terms)
            ports = inputs_for(SEGMENTS[seg])
            masked = np.full(M, np.nan)
            masked[ports] = q[ports]
            sparse_terms.append(3 * table(LocalScore(masked, p / net[-1], PRIMARY), SEGMENTS[seg]))
            survey_cost += 1 + len(ports)
            rules["pilot-" + "-".join(map(str, banks))] = [25, choose(terms, 1, (SINGLE, DOUBLE))]
        dense = sum(all_terms)
        reduced = dense.copy()
        reduced[:, DOUBLE, DOUBLE] = dense[:, FREE, DOUBLE]
        n = len(TRAIN)
        for key, used, kinds, cost in (
            ("dense", dense, (SINGLE, DOUBLE), 25 * n),
            ("omit-crossing", reduced, (SINGLE, DOUBLE), 25 * n),
            ("dense-direct", dense, (SINGLE,), 25 * n),
            ("sparse", sum(sparse_terms), (SINGLE, DOUBLE), survey_cost),
        ):
            rules[key] = [cost, choose(used, n, kinds)]
        rules["zero"] = [0, ()]
        rules["dense-constituents"] = [25 * n, [(i,) for group in rules["dense"][1] for i in group]]
        assert survey_cost == 264
        plans.append({"site": site, "section": name, "rules": rules})
    out.write_text(json.dumps(plans, sort_keys=True, indent=1) + "\n")


def evaluate(locked, output):
    truth, outcomes, times = [], [], []
    for (site, name, gx, gy), record in zip(plates(), json.loads(locked.read_text()), strict=True):
        assert (site, name) == (record["site"], record["section"])
        for banks in TEST:
            bank = "-".join(map(str, banks))
            net = assemble_plate(gx, gy, banks)
            a, b, g, src, m, r = net
            p, q = flow(net)
            ref = fixed_head(a, b, g, src)
            cap = ref + 2 * r / m**2
            np.testing.assert_allclose(p, ref, rtol=2e-8, atol=0)
            _, operator, _, _, op_labels, _, _, elapsed = service(net, "full", 0, False, 1, 2)
            times.append((site, name, bank, elapsed))
            labels = []
            for j in range(m - 1):
                changed = g.copy()
                changed[j:j + 2] *= 0.5
                h = fixed_head(a, b, changed, src)
                f = fixed_flux(a, b, changed, src)[0][src]
                np.testing.assert_allclose([f, operator[j]], h, rtol=2e-8, atol=0)
                label = 1 if h <= cap else -1
                assert label == (1 if f <= p + 2*r/m**2 else -1) == op_labels[j]
                labels.append(label)
                truth.append((site, name, bank, j, cap, h, f, operator[j], label))
            cache = {}
            for method, (cost, layout) in record["rules"].items():
                groups = tuple(map(tuple, layout))
                if groups not in cache:
                    cache[groups] = grade(groups, p, q, np.array(labels), r)
                lo, hi = cache[groups]
                outcomes.append((site, name, bank, method, cost, len(groups), lo, hi))
    write_rows(output / "aquifer-commission-pressure.csv",
               "site section banks target cap fixed_head fixed_flux rank_two label", truth)
    write_rows(output / "aquifer-commission-outcomes.csv",
               "site section banks rule setup meters guaranteed witnessed", outcomes)
    write_rows(output / "aquifer-commission-runtime.csv", "site section banks rank_two_s", times)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("lock", "grade"))
    p.add_argument("--output", type=Path, default=ROOT)
    p.add_argument("--lock-file", type=Path, default=ROOT / "aquifer-commission-lock.json")
    args = p.parse_args()
    if args.mode == "lock":
        lock(args.output / "aquifer-commission-lock.json")
    else:
        evaluate(args.lock_file, args.output)
