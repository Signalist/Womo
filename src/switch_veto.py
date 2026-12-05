"""Buy forecast-verification readings and decide whether to take the certified switch."""
import argparse
import csv
from fractions import Fraction
import gzip
from hashlib import sha256
from io import TextIOWrapper
import json

import numpy as np

from cutoff_audit import visible_choice
from decision_share import CONFIG, RESULTS
from veto_panels import simulation_stream, weather_stream

DOMAINS = ("weather", "burgers", "reaction")
SHARES = ((9, 10), (3, 4), (1, 2))
PAIRS = tuple((p, j) for p in range(3) for j in range(3) if p != j)
POLICIES = ("paid", "free", "pair", "raw", "reset", "unrestricted")
WIDTH = {"paid": 8, "free": 7, "pair": 6}


def exact_panel(free, values, menu, paid):
    """Represent issued forecasts and acquired labels in a common exact binary unit."""
    forecasts = np.vstack((free, menu))
    observed = np.r_[values, paid]
    present = np.isfinite(observed)
    parts = [float(x).as_integer_ratio() for x in np.r_[forecasts.ravel(), observed[present]]]
    unit = max(den for _, den in parts)
    integers = [num * (unit // den) for num, den in parts]
    labels = iter(integers[forecasts.size:])
    losses = [0] * forecasts.shape[1]
    unseen = []
    for i, has_label in enumerate(present):
        line = integers[3*i:3*i+3]
        if has_label:
            z = next(labels)
            losses = [loss + abs(x-z) for loss, x in zip(losses, line, strict=True)]
        else:
            unseen.append(line)
    return losses, unseen, len(forecasts)*unit


def margin(panel, p, j, num, den):
    losses, unseen, scale = panel
    g = [losses[p]-loss for loss in losses]
    margins = [den*g[j]-num*x for x in g]
    for line in unseen:
        pj = abs(line[p]-line[j])
        for k, x in enumerate(line):
            pk = abs(line[p]-x)
            margins[k] += min(num*pk-den*pj, (den-num)*pk-den*abs(line[j]-x))
    return Fraction(min(margins), den*scale)


def purchases(batch, p, rank, order, cash, whole):
    n, m, _ = batch.hidden_f.shape
    paid = np.full((n, m), np.nan)
    j = p.copy()
    resolved = np.zeros(n, bool)
    receipts = {}
    for i in rank:
        if cash == 0:
            break
        for depth in range(m+1):
            if not whole or depth in (0, m):
                panel = exact_panel(batch.free_f[i], batch.free_y[i], batch.hidden_f[i], paid[i])
                if depth == m:
                    action = int(np.argmin(panel[0]))
                else:
                    share = (1, 1) if whole else SHARES[0]
                    action = next((a for a in range(3) if margin(panel,p[i],a,*share) >= 0), -1)
                if action >= 0:
                    j[i] = action
                    resolved[i] = True
                    if not whole:
                        receipts[i] = panel
                    break
            if cash == 0:
                break
            pos = order[i, depth]
            paid[i, pos] = batch.read(i, pos)
            assert np.isfinite(paid[i, pos])
            cash -= 1
    return j, resolved, paid, receipts


def features(p, j, free, post):
    row = np.arange(len(p))
    d0 = free[row,p]-free[row,j]
    d1 = post[row,p]-post[row,j]
    return np.column_stack([((p == i) & (j == k)) for i,k in PAIRS] + [d0, d1-d0])


def choose(benefit, cost, balance, changed, constrained=True):
    veto = np.zeros(len(cost), bool)
    positive = np.flatnonzero(changed & (benefit > 0))
    if not constrained:
        veto[positive] = True
        return veto, balance
    def priority(i):
        return (cost[i] != 0, -Fraction(float(benefit[i]))/cost[i] if cost[i] else 0)
    for i in sorted(positive, key=priority):
        if cost[i] <= balance:
            veto[i] = True
            balance -= cost[i]
    return veto, balance


def dispatch(batch, name, budget, fits, balances):
    n, m, _ = batch.hidden_f.shape
    p, priority, _, _ = visible_choice(abs(batch.free_f-batch.free_y[:,:,None]),
                                       3 if name=="weather" else 1, batch.free_f.shape[1]+m)
    rank = np.argsort(-priority, kind="stable")
    order = np.argsort(-np.ptp(batch.hidden_f, axis=2), axis=1, kind="stable")
    j, resolved, paid, transcript = purchases(batch,p,rank,order,budget*m,False)
    whole, _, whole_paid, _ = purchases(batch,p,rank,order,budget*m,True)
    free, post, reference = batch.project(paid)
    x = features(p,j,free,post)
    zero = Fraction(0)
    receipts = {a: ([zero]*n, [zero]*n) for a in SHARES}
    for i, panel in transcript.items():
        for share, (base, cost) in receipts.items():
            base[i] = margin(panel,p[i],j[i],*share)
            cost[i] = base[i]-margin(panel,p[i],p[i],*share)
            assert base[i] >= 0 and cost[i] >= 0
    veto = {}
    if fits:
        predicted = {key: x[:,:width] @ fits[key] for key,width in WIDTH.items()}
        predicted.update(raw=x[:,6]+x[:,7], reset=predicted["paid"], unrestricted=predicted["paid"])
        base, cost = receipts[SHARES[0]]
        for key in POLICIES:
            cash = sum(base) + (0 if key=="reset" else balances[key])
            veto[key], balances[key] = choose(-predicted[key], cost, cash, j!=p, key!="unrestricted")
    # Only now may the evaluator see the complete current and future targets.
    actual, future, ref_loss, scorable = batch.score(reference)
    assert np.all(np.isfinite(future[scorable])) and np.all(np.isnan(future[~scorable]))
    training = []
    records = []
    for i in range(n):
        d = future[i,p[i]]-future[i,j[i]]
        if j[i]!=p[i] and scorable[i]:
            training.append([int(batch.group[i]),batch.epoch,*x[i],d])
        if not fits:
            continue
        gain = oracle = zero
        if resolved[i]:
            full, _, scale = exact_panel(batch.free_f[i],batch.free_y[i],batch.hidden_f[i],actual[i])
            gain = Fraction(full[p[i]]-full[j[i]],scale)
            oracle = Fraction(full[p[i]]-min(full),scale)
            assert gain >= Fraction(9,10)*oracle
        records.append([batch.group[i],batch.epoch,int(scorable[i]),p[i],j[i],whole[i],
            int(resolved[i]),np.isfinite(paid[i]).sum(),np.isfinite(whole_paid[i]).sum(),
            x[i,6],x[i,7],*future[i],ref_loss[i],gain,oracle,
            *(vec[i] for pair in receipts.values() for vec in pair),
            *(int(veto[key][i]) for key in POLICIES)])
    return training, records


def run(name, test):
    fit_path = CONFIG/f"switch_veto_{name}_fit.json"
    fits = json.loads(fit_path.read_text())["coefficients"] if test else None
    batches, sources = weather_stream(test) if name=="weather" else simulation_stream(name,test)
    balances = dict.fromkeys(POLICIES, Fraction(0))
    total = 0
    training = []
    phase = "test" if test else "cal"
    ledger = RESULTS/f"switch_veto_{name}_{phase}.csv.gz"
    staged = ledger.with_suffix(".part")
    with staged.open("wb") as raw, gzip.GzipFile(filename="",mode="wb",fileobj=raw,mtime=0) as zipped, TextIOWrapper(zipped) as stream:
        writer = csv.writer(stream, lineterminator="\n")
        header = ["group","epoch","scorable","p","j","whole","resolved","depth","whole_depth",
                  "free_contrast","paid_increment","future0","future1","future2","reference","gain","oracle",
                  "h90","c90","h75","c75","h50","c50",*POLICIES]
        writer.writerow(header if test else ["group","epoch",*(f"pair{i}{j}" for i,j in PAIRS),"free","increment","gain"])
        for batch in batches:
            n = len(batch.group)
            budget = (total+n)//32-total//32 if name=="weather" else 16
            train_rows, rows = dispatch(batch,name,budget,fits,balances)
            if not test:
                training.extend(train_rows)
            writer.writerows(rows if test else train_rows)
            total += n
    staged.replace(ledger)
    if not test:
        data = np.asarray(training)[:,2:]
        fit = dict(eligible=total, changed_scored=len(data), training_sha256=sha256(ledger.read_bytes()).hexdigest(),
                   coefficients={k: np.linalg.lstsq(data[:,:v],data[:,-1],rcond=None)[0].tolist()
                                 for k,v in WIDTH.items()})
        encoded = json.dumps(fit,indent=2,allow_nan=False)+"\n"
        if fit_path.exists() and fit_path.read_text()!=encoded:
            raise ValueError(f"Recomputed coefficients differ from frozen {fit_path}")
        fit_path.write_text(encoded)
    elif sources:
        (RESULTS/"switch_veto_weather_sites.json").write_text(json.dumps(sources,indent=2)+"\n")
    print(name,phase,"eligible",total,"sha256",sha256(ledger.read_bytes()).hexdigest(),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase",choices=("fit","test"))
    parser.add_argument("domain",choices=DOMAINS)
    args = parser.parse_args()
    run(args.domain,args.phase=="test")
