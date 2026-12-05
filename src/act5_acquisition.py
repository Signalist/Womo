"""Retrospective ACT5 voltage forecasting with whole native drive packets."""
import argparse
import csv
from functools import lru_cache
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

import numpy as np
from scipy.io import loadmat


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/icml/act5_acquisition.json"
OUT = ROOT / "results/icml"
MODES = ("certificate", "mean_gain", "spread", "first")
SCALE = 1000  # integer units of share, each worth 0.1 percentage points
DESIGN = SCALE // 10


def fetch_record(name, manifest, mirror, *, frames=1500):
    row = manifest["records"][name]
    path = ROOT / "data/act5_acquisition" / name
    if mirror is not None:
        candidates = sorted(mirror.glob("act*/" + name))
        if candidates:
            path = candidates[0]
    if not path.exists():
        repo = row.get("repository","orajabi/ACT5-Dataset")
        revision = row.get("revision") or manifest["revision"]
        url = f"https://raw.githubusercontent.com/{repo}/{revision}/" + row["path"]
        with urlopen(url, timeout=120) as stream:
            raw = stream.read()
        if len(raw) != row["bytes"] or sha256(raw).hexdigest() != row["sha256"]:
            raise ValueError(f"Publisher data differ from the manifest for {name}")
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            try:
                stream.write(raw)
                stream.flush()
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)
    if sha256(path.read_bytes()).hexdigest() != row["sha256"]:
        raise ValueError(f"Wrong source bytes for {name}")
    volts = loadmat(path, variable_names=["frame_voltage"])["frame_voltage"]
    if volts.shape != (32,31,frames) or not np.isfinite(volts).all():
        raise ValueError(f"Unexpected frame dimensions or missing voltages for {name}")
    return np.rint(volts.real.T * 1e9).astype(np.int64)


def contributions(gain, s):
    """Numerator of gain(action) minus s/SCALE times gain(rival)."""
    return SCALE * gain[..., :, None] - s * gain[..., None, :]


def revealed_gain(menu, target, p):
    loss = abs(menu - target[..., None]).sum(axis=-2)
    return loss[..., [p]] - loss


def endpoints(menu, p):
    """The minimum over a scalar target is attained at the incumbent or rival."""
    dist = abs(menu[..., :, None] - menu[..., None, :])
    to_p = dist[..., p, :]
    return to_p[..., :, None], to_p[..., None, :], dist


def missing_floor(parts, s):
    to_action, to_rival, pair = parts
    low = -SCALE * to_action + s * to_rival
    high = (SCALE - s) * to_rival - SCALE * pair
    return np.minimum(low, high).sum(axis=-3)


def issued(history):
    return np.stack((history[-1], np.rint(history[-4:].mean(axis=0)),
                     np.rint(history.mean(axis=0))), axis=-1).astype(np.int64)


def public_terms(menu, common):
    free = menu[:7].reshape(-1, 3)
    current_loss = abs(free - common.reshape(-1, 1)).sum(axis=0)
    p = int(current_loss.argmin())
    known = current_loss[p] - current_loss
    hidden = menu[7:].reshape(6, -1, 3)
    parts = endpoints(hidden, p)
    floor = missing_floor(parts, DESIGN)
    base = contributions(known, DESIGN) + floor.sum(axis=0)
    # Each of three full model packets is one possible response, jointly for all its electrodes.
    costs = parts[2].sum(axis=1)
    gain = costs[..., [p]] - costs
    return p, known, hidden, base, floor, gain


def nominate(menu, common):
    p, known, hidden, base, floor, gain = public_terms(menu, common)
    conditional = base + contributions(gain, DESIGN) - floor[:, None]
    certified_values = conditional.min(axis=-1).max(axis=-1).sum(axis=-1)
    # Multiply all mean gains by three to keep comparison and tie-breaking exact.
    total = 3 * known + gain.sum(axis=(0, 1))
    expected_values = (total + 3 * gain - gain.sum(axis=1)[:, None]).max(axis=-1).sum(axis=-1)
    spread = np.ptp(hidden, axis=-1).sum(axis=-1)
    return p, known, hidden, base, floor, np.array(
        [certified_values.argmax(), expected_values.argmax(), spread.argmax(), 0])


class Archive:
    def __init__(self):
        self.names = []
        self.public = []
        self.floors = []
        self.rows = []

    def append(self, name, voltage):
        for start in range(0, len(voltage) - 15, 16):
            history = voltage[start:start+8]
            menu = issued(history)
            current = voltage[start+8]
            p, known, hidden, base, floor, packets = nominate(menu, current[:7])
            actions = []
            for packet in packets:
                obs = current[7+4*packet:11+4*packet].reshape(-1)
                gain = revealed_gain(hidden[packet], obs, p)
                lower = base - floor[packet] + contributions(gain, DESIGN)
                actions.append(int(lower.min(axis=-1).argmax()))
            # All four packet bookings and final actions have now been fixed.
            paid_gains = revealed_gain(hidden, current[7:].reshape(6,-1), p)
            current_loss = abs(menu - current[..., None]).sum(axis=(0,1))
            future = voltage[start+12]
            future_mse = np.square((menu - future[..., None]).astype(float) / 1000).mean(axis=(0,1))
            updated = menu[..., 2].copy()
            sel = packets[0]
            updated[:7] = current[:7]
            updated[7+4*sel:11+4*sel] = current[7+4*sel:11+4*sel]
            row = dict(record=name, start=start, provisional=p, available_nv=int(current_loss[p]-current_loss.min()),
                       provisional_mae_uv=current_loss[p]/992000., provisional_mse_uv2=future_mse[p],
                       direct_mse_uv2=np.mean(np.square((updated-future).astype(float)/1000)))
            for j,mse in enumerate(future_mse):
                row[f"fixed{j}_mse_uv2"] = mse
            for key, packet, action in zip(MODES, packets, actions, strict=True):
                row.update({key+"_packet":int(packet), key+"_action":action,
                            key+"_gain_nv":int(current_loss[p]-current_loss[action]),
                            key+"_mae_uv":current_loss[action]/992000., key+"_mse_uv2":future_mse[action]})
            self.rows.append(row)
            self.names.append(name)
            self.public.append(np.vstack((known, paid_gains)))
            self.floors.append(endpoints(hidden,p))

    def seal(self):
        self.names = np.array(self.names)
        self.public = np.stack(self.public)
        self.floors = tuple(np.stack(x) for x in zip(*self.floors, strict=True))
        self.optimistic_action = self.floors[0].sum(axis=-3)
        self.optimistic_rival = self.floors[2].sum(axis=-3)
        self.packets = np.array([[row[m+"_packet"] for m in MODES] for row in self.rows])
        self.actions = np.array([[row[m+"_action"] for m in MODES] for row in self.rows])

    def components(self, s):
        floor = missing_floor(self.floors, s)
        observed = contributions(self.public[:, 1:], s)
        ideal = (SCALE-s)*self.optimistic_action + s*self.optimistic_rival
        return contributions(self.public[:, 0], s) + floor.sum(axis=1), observed-floor, ideal-floor

    @lru_cache(maxsize=200)
    def margins(self, s):
        base, delta, ideal_delta = self.components(s)
        all_options = (base[:, None] + delta).min(axis=-1)
        ids = np.arange(len(self.rows))[:, None]
        actual = all_options[ids, self.packets, self.actions]
        best = all_options.max(axis=(1,2))
        best_possible = (base[:, None] + ideal_delta).min(axis=-1).max(axis=(1,2))
        assert np.all(best_possible>=best)
        return np.column_stack((actual, best, best_possible))

    def brackets(self, indices):
        def margin(s, k):
            return self.margins(s)[indices, k].sum()
        result = {}
        for k, method in enumerate((*MODES, "hindsight", "optimistic")):
            lo, hi = 0, SCALE+1
            if margin(0,k) < 0:
                result[method] = None
                continue
            while hi-lo>1:
                mid = (lo+hi)//2
                if margin(mid,k)>=0:
                    lo = mid
                else:
                    hi = mid
            result[method] = [lo/SCALE, min(hi,SCALE)/SCALE]
        return result

    def cost_frontier(self, base, delta):
        columns = []
        for count in range(7):
            winners = []
            for subset in combinations(range(6),count):
                policy = base if not subset else base + delta[:,subset].sum(axis=1)
                winners.append(policy.min(axis=-1).max(axis=-1))
            columns.append(np.max(winners, axis=0))
        return np.column_stack(columns)


def summarize(archive):
    base, real, ideal = archive.components(DESIGN)
    frontier = archive.cost_frontier(base, real)
    optimistic = archive.cost_frontier(base, ideal)
    assert np.all(optimistic>=frontier)
    # Independent of all hidden readings. Exclude the incumbent itself.
    widths = archive.optimistic_action[...,0]
    best_switch = archive.public[:,0] + 2*widths.max(axis=1) - widths.sum(axis=1)
    for i, row in enumerate(archive.rows):
        gains = np.delete(best_switch[i], row["provisional"])
        row["most_favorable_guaranteed_switch_gain_nv"] = int(gains.max())

    result = {}
    for name in ("pooled", *sorted(set(archive.names))):
        ids = np.ones(len(frontier),bool) if name=="pooled" else archive.names==name
        rows = [r for r,keep in zip(archive.rows,ids,strict=True) if keep]
        available = sum(r["available_nv"] for r in rows)
        def avg(col):
            return float(np.mean([r[col] for r in rows]))
        surplus = frontier[ids].sum(axis=0)
        assert (np.diff(surplus)>=0).all() and surplus[-1]>=0
        ideal_surplus = optimistic[ids].sum(axis=0)
        assert (np.diff(ideal_surplus)>=0).all()
        switches = [row["most_favorable_guaranteed_switch_gain_nv"] for row in rows]
        result[name] = dict(optimistic_packets_for_ten_percent=int(np.flatnonzero(ideal_surplus>=0)[0]),
                            optimistic_surplus_integer_by_cap=ideal_surplus.tolist(),
                            windows_ruling_out_positive_switch=sum(x<=0 for x in switches),
                            windows_ruling_out_even_tied_switch=sum(x<0 for x in switches),
                            windows=len(rows), share_brackets=archive.brackets(ids),
                            hindsight_packets_for_ten_percent=int(np.flatnonzero(surplus>=0)[0]),
                            hindsight_surplus_integer_by_cap=surplus.tolist(),
                            available_mae_uv=available/(len(rows)*992000),
                            provisional_mae_uv=avg("provisional_mae_uv"),
                            actual_share={}, harms={}, current_mae_uv={}, future_mse_uv2={})
        for mode in MODES:
            r = result[name]
            gain = [row[mode+"_gain_nv"] for row in rows]
            r["actual_share"][mode] = sum(gain)/available if available else None
            r["harms"][mode] = sum(x<0 for x in gain)
            r["current_mae_uv"][mode] = avg(mode+"_mae_uv")
        result[name]["future_mse_uv2"] = {k:avg(k+"_mse_uv2") for k in
                                          (*MODES,"provisional","direct","fixed0","fixed1","fixed2")}
    pooled = result["pooled"]
    bounds = pooled["share_brackets"]
    def ends(key):
        return bounds[key] or [-1.,0.]
    future = pooled["future_mse_uv2"]
    records = [v["future_mse_uv2"] for n,v in result.items() if n!="pooled"]
    wins = {k:sum(v["certificate"] < v[k] for v in records) for k in MODES[1:]}
    reduction = 1 - future["certificate"]/min(future[k] for k in MODES[1:])
    pooled["current_gate_pass"] = ends("certificate")[0]>=.10 and all(
        ends("certificate")[0] >= ends(k)[1]+.05 for k in MODES[1:])
    pooled["future_gate_pass"] = reduction>=.02 and all(v>=7 for v in wins.values())
    pooled["future_reduction_vs_best_matched"] = reduction
    pooled["record_wins"] = wins
    return result


def run(phase, mirror):
    manifest = json.loads(CONFIG.read_text())
    archive = Archive()
    for name in manifest["records"]:
        cal = name.endswith(("_23kHz.mat","_199kHz.mat"))
        if cal == (phase=="cal"):
            archive.append(name, fetch_record(name, manifest, mirror))
    archive.seal()
    result = summarize(archive)
    with (OUT / f"act5_acquisition_{phase}.csv").open("w",newline="") as f:
        writer = csv.DictWriter(f,archive.rows[0],lineterminator="\n")
        writer.writeheader()
        writer.writerows(archive.rows)
    (OUT / f"act5_acquisition_{phase}.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(phase, result["pooled"],flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase",choices=("cal","test"))
    parser.add_argument("--mirror",type=Path)
    args = parser.parse_args()
    run(args.phase,args.mirror)
