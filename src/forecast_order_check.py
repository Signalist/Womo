"""Independently price every actual subset, and test the binary price against small exact grids."""
from datetime import datetime, timedelta, timezone
from fractions import Fraction
from hashlib import sha256
from itertools import permutations, product
import json

import numpy as np
import pandas as pd

from forecast_suffix import OUT, ROOT
from forecast_suffix_weather_check import forecasts, station_hours

UNITS = (0, 1, 2)
VERTICES = np.asarray(list(product(UNITS, repeat=3)))
PERMUTATIONS = list(permutations(UNITS))
NAMES = [''.join(str(i+1) for i in order) for order in PERMUTATIONS]


def binary_price(widths, realized, offset, tie_challenger):
    total_width = sum(widths)
    def wins(margin):
        return margin > 0 or (margin == 0 and tie_challenger)
    challenger = wins(offset + sum(realized))
    sign = 1 if challenger else -1
    gains = sorted((w + sign*x for w,x in zip(widths,realized,strict=True)), reverse=True)
    certified = offset - sign*total_width
    for d in range(len(widths)+1):
        if wins(certified) == challenger:
            return d
        certified += sign*gains[d]
    raise AssertionError('Full reads must resolve the action')


def binary_check():
    # Directly evaluate robust scores at every permanent/missing endpoint.
    checked = tie_cases = 0
    widths = (2, 1)
    for s, public, u, tie_challenger in product(
            [Fraction(0), Fraction(1,10), Fraction(1,2), Fraction(1)], range(-5,1), range(3), (False,True)):
        rho = (1-s)/(1+s)
        alphabet = [(-w, 0, w, None) for w in widths]
        real, label = {}, {}
        for reply in product(*alphabet):
            observed = public+sum(v for v in reply if v is not None)
            unread = u+sum(w for w,v in zip(widths,reply,strict=True) if v is None)
            possible_gains = (observed-unread, observed+unread)
            actions = [min((z if a else 0)-s*max(0,z) for z in possible_gains) for a in (0,1)]
            value = actions[1]-actions[0]
            real[reply] = [v if v is not None else -rho*w for w,v in zip(widths,reply,strict=True)]
            margin = public-rho*u+sum(real[reply])
            assert (value>0)-(value<0) == (margin>0)-(margin<0)
            label[reply] = value>0 or (value==0 and tie_challenger)
            tie_cases += int(value==0)
        for reply, outcome in label.items():
            costs = []
            for mask in range(4):
                others = [a for z,a in label.items() if all(z[i]==reply[i] for i in range(2) if mask & (1<<i))]
                if all(a==outcome for a in others):
                    costs.append(mask.bit_count())
            assert min(costs)==binary_price(widths,real[reply],public-rho*u,tie_challenger)
            checked += 1

    # The n-dimensional counterexamples use legal absolute-loss replies. All
    # cardinalities below are computed from physical forecasts and completions.
    separations = []
    for n in range(2,11):
        w = np.array([2**i for i in range(n)])
        def challenger(y):
            return (abs(y+w)-abs(y-w)).sum() > 0
        for signs in product((-1,1), repeat=n):
            assert challenger(w*np.array(signs)) == (signs[-1]>0)
        middle = np.zeros(n,dtype=int)
        assert not challenger(middle)
        for i in range(n):
            changed = middle.copy()
            changed[i] = w[i]
            assert challenger(changed)
        separations.append(dict(units=n, vertex_depth=1, real_depth=n))
    return dict(binary_exact_transcripts=checked, binary_terminal_ties=tie_cases, depth_separations=separations)


def score(g):
    return 1000*g[..., :, None]-100*g[...,None,:]


def scenarios(f, incumbent):
    # Construct each native reply in observation space and then score it.
    y = f[np.arange(3), VERTICES]
    losses = abs(y[:,:,None]-f).sum(axis=1)
    available = score(losses[:,[incumbent]]-losses)
    scalar_losses = abs(f[:,:,None]-f[:,None,:])
    hidden = score(scalar_losses[..., [incumbent]]-scalar_losses).min(axis=1).sum(axis=0)
    return np.concatenate((available,hidden[None]))


def check_case(f, target, valid, row):
    m = np.rint(f[:18]*1e6).astype(np.int64).reshape(6,3,3)
    t = np.rint(target[:2]*1e6).astype(np.int64)
    loss = abs(m[:2]-t[...,None]).sum(axis=(0,1))
    p = int(loss.argmin())
    fixed = score(loss[p]-loss)+scenarios(m[5],p)[-1]
    books = [scenarios(unit,p) for unit in m[2:5]]
    actual = []
    for b in UNITS:
        if valid[b]:
            v = abs(m[2+b]-np.rint(target[2+b]*1e6).astype(np.int64)[:,None]).sum(axis=0)
            actual.append(score(v[p]-v))
        else:
            actual.append(books[b][-1])
    label = int((fixed+sum(actual)).min(axis=1).argmax())
    assert label==row['action']
    def labels(state, remaining, required):
        # If the complete model replies refute the proposed label, no enumeration
        # is needed. Otherwise explicitly construct all scalar and missing replies.
        if remaining:
            coarse = state + sum(a[[0,13,26,27]] for a in remaining)
            if np.any(coarse.min(axis=-1).argmax(axis=-1)!=required):
                return False
        values = state[None]
        for unit in reversed(remaining):
            values = (unit[:,None]+values).reshape(-1,3,3)
        return np.all(values.min(axis=-1).argmax(axis=-1)==required)
    determined = {}
    for mask in range(8):
        state = fixed+sum(a for i,a in enumerate(actual) if mask & (1<<i))
        remaining = [a for i,a in enumerate(books) if not mask & (1<<i)]
        determined[mask] = labels(state,remaining,label)
    assert sum(1<<mask for mask,ok in determined.items() if ok)==row['certificates']
    assert min(mask.bit_count() for mask,ok in determined.items() if ok)==row['minimum']
    for name, order in zip(NAMES+['spread'],PERMUTATIONS+[sorted(UNITS,key=lambda i:-np.ptp(m[i+2],axis=1).sum())],strict=True):
        prefix = 0
        for b in order:
            if determined[prefix]:
                break
            prefix |= 1<<b
        assert prefix==row[name]

    mask = 0
    state = fixed
    while not determined[mask]:
        options = []
        for b in UNITS:
            if mask & (1<<b):
                continue
            other = [books[i] for i in UNITS if i!=b and not mask & (1<<i)]
            votes = 0
            for k in (0,13,26):
                hypothetical = state+books[b][k]
                trial = hypothetical+sum(a[-1] for a in other)
                votes += labels(hypothetical,other,int(trial.min(axis=1).argmax()))
            options.append((votes,int(np.ptp(m[b+2],axis=1).sum()),-b))
        b = -max(options)[2]
        mask |= 1<<b
        state = state+actual[b]
    assert mask==row['adaptive']


def main():
    frame = pd.read_csv(OUT/'forecast_order_weather.csv.gz',dtype={'station':str})
    cfg = ROOT/'configs/icml'
    model = json.loads((cfg/'joint_decode_weather_lock.json').read_text())['model']
    reduced = json.loads((cfg/'native_menu_fit.json').read_text())['reduced_model']
    stats = json.loads((OUT/'forecast_order_weather.json').read_text())
    counter = 0
    for entry in json.loads((cfg/'order_weather.json').read_text())['records']:
        _,station,year = entry['key']
        path = ROOT/'data/packet_value/ndbc'/f'{station}h{year}.txt.gz'
        assert sha256(path.read_bytes()).hexdigest()==entry['sha256']
        x,ok = station_hours(path,year)
        ids = np.flatnonzero(ok[:,:5].all(axis=1)) if ok is not None else []
        assert len(ids)==stats['sources'][station]
        sub = frame[frame.station==station].to_dict(orient='records')
        for i,row in zip(ids,sub,strict=True):
            time = datetime(year,1,1,tzinfo=timezone.utc)+timedelta(hours=int(12*i)+2)
            assert row['issue']==time.isoformat()
            f = forecasts(x[i],time,(reduced,model))
            check_case(f,x[i,3:9],ok[i,5:8],row)
            counter+=1
    assert counter==len(frame)==stats['windows']
    raw_cost = {}
    for name in NAMES+['spread','adaptive']:
        masks = frame[name].tolist()
        assert sum(m.bit_count() for m in masks)==stats['policies'][name]['paid']
        raw_cost[name]=sum((m|(m>>1)).bit_count() for m in masks)
    chronological = stats['policies']['123']['paid']
    adaptive = stats['policies']['adaptive']['paid']
    extra_stamps = raw_cost['adaptive']-adaptive
    # An extra predecessor timestamp can cost a fraction of a full packet. The two
    # realized policy prices are affine between free and full timestamp charges.
    crossing = (chronological-adaptive)/extra_stamps if extra_stamps else None
    minimum_raw = sum(min((m|(m>>1)).bit_count() for m in range(8) if code & (1<<m))
                      for code in frame.certificates)
    slope = sum(not any(m.bit_count()==d and (m|(m>>1))==m and code & (1<<m) for m in range(8))
                for code,d in zip(frame.certificates,frame.minimum,strict=True))
    intercept = int(frame.minimum.sum())
    assert intercept+slope == minimum_raw
    for tenth in range(11):
        actual = sum(min(10*m.bit_count()+tenth*((m>>1)&~m).bit_count()
                         for m in range(8) if code & (1<<m)) for code in frame.certificates)
        assert actual == 10*intercept+tenth*slope
    earliest_sum = earliest_price = delayed = 0
    for chronological_mask, adaptive_mask, code in zip(frame['123'],frame.adaptive,frame.certificates,strict=True):
        certs = [m for m in range(8) if code & (1<<m)]
        first = min(m.bit_length() for m in certs)
        assert first==chronological_mask.bit_length()
        earliest_sum += first
        earliest_price += min(m.bit_count() for m in certs if m.bit_length()==first)
        delayed += int(adaptive_mask.bit_length()>first)
    result = dict(**binary_check(), verified_arrivals=counter, exact_subset_decisions=8*counter,
                  earliest_release_slot_sum=earliest_sum, adaptive_later_than_earliest=delayed,
                  minimum_price_at_earliest_release=earliest_price,
                  minimum_indexed_price=intercept, minimum_price_slope_per_stamp=slope,
                  archive_cost_with_uncached_predecessor_timestamps=raw_cost,
                  raw_per_arrival_hindsight_minimum=minimum_raw,
                  crossover_stamp_fraction_adaptive_vs_chronological=crossing)
    (OUT/'forecast_order_check.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result,flush=True)


if __name__=='__main__':
    main()
