"""Estimate top-budget correction yield with randomly thresholded, partially read windows."""
import argparse
import csv
from dataclasses import dataclass
import json

import numpy as np
from scipy.stats import beta

from cutoff_audit import ALPHA, CONFIG, CUTOFFS, DIVISORS, DOMAINS, RESULTS, SCALE, top, visible_choice
from native_paid_bounds import archive_windows
from native_swap_audit import field_forecasts, velocity
from severity_audit import kl_upper

PRICES = CONFIG / "scalar_prices.json"


def encode(issued, target, seen, channels):
    visible_loss = abs(target[:, seen, None] - issued[:, seen])
    winner, priority, _, losses = visible_choice(visible_loss, channels, issued.shape[1])
    known = losses[np.arange(len(winner)), winner, None] - losses
    hidden = issued[:, ~seen]
    chosen = np.take_along_axis(hidden, winner[:, None, None], axis=2)
    order = np.argsort(-abs(hidden-chosen).max(2), axis=1, kind="stable")
    forecasts = np.take_along_axis(hidden, order[:, :, None], axis=1)
    truth = np.take_along_axis(target[:, ~seen], order, axis=1)
    return np.column_stack((priority, winner, known, forecasts.reshape(len(winner), -1), truth))


@dataclass
class Windows:
    priority: np.ndarray
    known: np.ndarray
    hidden: np.ndarray
    chosen: np.ndarray
    truth: np.ndarray
    remaining: np.ndarray
    unit: float

    @classmethod
    def unpack(cls, packed, m, unit):
        forecasts = packed[:, 5:5+3*m].reshape(-1,m,3)
        chosen = np.take_along_axis(forecasts, packed[:,1].astype(int)[:,None,None], axis=2)
        width = abs(forecasts-chosen)/unit
        remaining = np.zeros((len(packed),m+1,3))
        remaining[:, :-1] = np.cumsum(width[:, ::-1], axis=1)[:, ::-1]
        return cls(packed[:,0], packed[:,2:5]/unit, forecasts, chosen, packed[:,-m:], remaining, unit)

    def read(self, i, start, end):
        truth = self.truth[i, start:end, None]
        return (abs(truth-self.chosen[i,start:end])-abs(truth-self.hidden[i,start:end]))/self.unit


def archives(calibration):
    tag, year = ("sparse",2022) if calibration else ("scalar",2024)
    scales = json.loads(SCALE.read_text())
    def weather(issued, anchor, target, transform):
        row = encode(issued,target,np.arange(18)<12,3)
        return row[:,0],row
    records = json.loads((CONFIG/f"{tag}_weather.json").read_text())
    metadata, _, packed = archive_windows(records,year,weather)
    yield "weather",Windows.unpack(packed,6,18*scales["weather"]),metadata
    sources = json.loads((CONFIG/f"{tag}_fields.json").read_text())
    seen = np.zeros((8,8,2),bool)
    seen[1::4,1::4] = True
    for name in DOMAINS[1:]:
        parts, groups = [], []
        for source in sources:
            if source["dataset"] == name:
                pred,target = field_forecasts(velocity(source))
                parts.append(encode(pred.reshape(-1,128,3),target.reshape(-1,128),seen.ravel(),2))
                groups.append(dict(unit=source["filename"],windows=len(target)))
        yield name,Windows.unpack(np.concatenate(parts),120,128*scales[name]),groups


def bounds(contrast, radius):
    return np.clip((contrast-radius).max(axis=-1),0,1), np.clip((contrast+radius).max(axis=-1),0,1)


def calibration_price(data, b, t):
    keep = np.argsort(-data.priority, kind="stable")[b-b//4:]
    contrast = data.known[keep].copy()
    mass_by_depth = []
    for k in range(data.truth.shape[1]):
        lo,hi = bounds(contrast,data.remaining[keep,k])
        mass_by_depth.append(float(np.maximum(hi-np.maximum(lo,t),0).sum()))
        contrast += data.read(keep,k,k+1)[:,0]
    return sum(mass_by_depth)/mass_by_depth[0] if mass_by_depth[0] else 1.


class Meter:
    def __init__(self, data, budget):
        self.data = data
        self.limit = budget
        self.spent = 0
        self.depth = np.zeros(len(data.priority),int)
        self.contrast = data.known.copy()
        self.m = data.truth.shape[1]

    def advance(self,i,count):
        start = self.depth[i]
        count = min(count,self.m-start,self.limit-self.spent)
        if count:
            end = start+count
            self.contrast[i] += self.data.read(i,start,end).sum(0)
            self.depth[i] = end
            self.spent += count

    def interval(self,i):
        return bounds(self.contrast[i], self.data.remaining[i,self.depth[i]])


def binomial_upper(hits, trials):
    return float(beta.isf(float(ALPHA), hits+1, trials-hits)) if hits<trials else 1.


def purchase(data, ranks, b, t, draws, thresholds, whole):
    m = data.truth.shape[1]
    s = b//4
    core,tail = ranks[:b-s],ranks[b-s:]
    meter = Meter(data,b*m)
    for i in core:
        meter.advance(i,m)
    initial_lo, initial_hi = bounds(data.known,data.remaining[:,0])
    floor = np.maximum(initial_lo,t)
    width = np.maximum(initial_hi-floor,0)
    mass = float(width[tail].sum())
    trace, fractions = [], []
    for window,threshold in zip(draws,thresholds,strict=True):
        before = meter.spent
        if whole:
            meter.advance(window,m)
        lo,hi = meter.interval(window)
        while lo<=threshold<hi and meter.spent<meter.limit:
            meter.advance(window,1)
            lo,hi = meter.interval(window)
        answer = 1 if lo>threshold else (0 if hi<=threshold else -1)
        trace.append((int(window),float(threshold),answer,meter.spent-before))
        if whole:
            assert meter.depth[window]==m
            fractions.append(max(0.,float(hi)-floor[window])/width[window])
    audit_spent = meter.spent-(b-s)*m
    for i in tail:
        if meter.spent==meter.limit:
            break
        meter.advance(i,m)
    assert meter.spent==b*m
    lower,upper = meter.interval(np.arange(len(ranks)))
    done = meter.depth==m
    obtained = float(lower[done].sum())
    baseline = b*t + np.maximum(lower[core]-t,0).sum() + np.maximum(initial_lo[tail]-t,0).sum()
    deterministic = top(upper,b)
    hits = sum(row[2]!=0 for row in trace)
    bin_upper = min(deterministic,baseline+mass*binomial_upper(hits,len(trace)))
    endpoint = bin_upper
    if whole and mass:
        endpoint = min(deterministic, baseline+mass*kl_upper(np.clip(np.mean(fractions),0,1),len(trace),ALPHA))
    def certified(value):
        return float(min(1.,obtained/value)) if value else 1.
    report = dict(trials=len(trace),hits=sum(row[2]==1 for row in trace),unresolved=sum(row[2]<0 for row in trace),
                  unique_trial_windows=len(set(draws)),trial_scalars=int(audit_spent),scalar_cost=int(meter.spent),
                  completed=int(done.sum()),obtained=obtained,upper=float(endpoint),certificate=certified(endpoint),
                  binomial_certificate=certified(bin_upper))
    return report,trace,(meter.depth,lower,upper)


def audit(data,b,t,mean_cost,seed):
    ranks = np.argsort(-data.priority,kind="stable")
    s = b//4
    tail = ranks[b-s:]
    m = data.truth.shape[1]
    lo,hi = bounds(data.known,data.remaining[:,0])
    floor = np.maximum(t,lo)
    widths = np.maximum(hi-floor,0)
    weight = widths[tail].sum()
    trials = max(s,int(.8*m*s/mean_cost)) if weight else 0
    draws = np.random.default_rng(seed).choice(tail,size=trials,p=widths[tail]/weight) if weight else np.empty(0,int)
    thresholds = floor[draws] + np.random.default_rng(seed+100).random(trials)*widths[draws]
    y = np.clip((data.known+data.read(slice(None),0,m).sum(1)).max(1),0,1)
    oracle,direct = top(y,b), float(y[ranks[:b]].sum())
    methods, traces, ledger = {},{},[data.priority,y,lo,hi]
    for mode,n in (("partial",trials),("whole",s),("short",s)):
        result,trace,cols = purchase(data,ranks,b,t,draws[:n],thresholds[:n],mode=="whole")
        methods[mode] = result
        result.update(actual=result["obtained"]/oracle if oracle else 1.,retention=result["obtained"]/direct if direct else 1.)
        traces[mode] = trace
        ledger.extend(cols)
        assert np.all((cols[1]<=y+1e-10)&(y<=cols[2]+1e-10))
        for window,threshold,answer,_ in trace:
            assert answer<0 or answer==int(y[window]>threshold)
    primary,control = methods["partial"],methods["whole"]
    report = dict(n=len(y),budget=b,scalar_price=m,cutoff=t,oracle=oracle,direct=direct,**methods,
                  practical_gate=primary["certificate"]>=.5 and primary["retention"]>=.9,
                  comparative_gate=primary["certificate"]>=control["certificate"]+.05 and primary["obtained"]>=control["obtained"])
    return report,traces,np.column_stack(ledger)


def run(action):
    cutoffs = json.loads(CUTOFFS.read_text())
    if action=="fit":
        prices = {name:calibration_price(data,len(data.priority)//DIVISORS[name],cutoffs[name])
                  for name,data,_ in archives(True)}
        payload = json.dumps(prices,indent=2)+"\n"
        if PRICES.exists():
            assert PRICES.read_text()==payload
        else:
            PRICES.write_text(payload)
        print(prices)
        return
    prices = json.loads(PRICES.read_text())
    results = {}
    for idx,(name,data,groups) in enumerate(archives(False)):
        report,traces,ledger = audit(data,len(data.priority)//DIVISORS[name],cutoffs[name],prices[name],734210+idx)
        results[name] = dict(**report,groups=groups)
        header = ["priority","utility","initial_low","initial_high"]
        for mode in traces:
            header.extend(f"{mode}_{field}" for field in ("depth","lower","upper"))
        np.savetxt(RESULTS/f"scalar_{name}_windows.csv",ledger,fmt="%.17g",delimiter=",",header=",".join(header),comments="")
        with (RESULTS/f"scalar_{name}_trials.csv").open("w",newline="") as handle:
            writer = csv.writer(handle,lineterminator="\n")
            writer.writerow(("mode","window","threshold","answer","new_scalars"))
            for mode,trace in traces.items():
                writer.writerows((mode,*row) for row in trace)
        print(name,report["partial"],flush=True)
    (RESULTS/"scalar_audit.json").write_text(json.dumps(results,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action",choices=("fit","test"))
    run(parser.parse_args().action)
