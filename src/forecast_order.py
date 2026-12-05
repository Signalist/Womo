"""Cost of random-access retrieval when the full robust forecast choice must be preserved."""
import csv
import gzip
from hashlib import sha256
import io
from itertools import permutations
import json

import numpy as np
import pandas as pd

from forecast_suffix import COLUMNS, FIT, OLD, OUT, ROOT, fetch, forecast, restricted, weather_sequence
from forecast_suffix_weather_check import catalog, terms

ORDERS = tuple(permutations(range(3)))
ORDER_NAMES = tuple("".join(str(i+1) for i in order) for order in ORDERS)
ALL = (0, 1, 2)
COHERENT = [0, 13, 26, 27]  # Three full-model packet replies, then unavailable.


class Replies:
    def __init__(self, menu, incumbent):
        self.books = [catalog(unit, incumbent) for unit in menu]
        self.width = np.ptp(menu, axis=-1).sum(axis=1)
        # A jointly valid coarse reply can disprove constancy quickly. The table of
        # all independent mixed replies is constructed only if coarse replies agree.
        self.coherent = {}
        self.joint = {}
        for mask in range(8):
            left = [b for b in ALL if not mask & (1 << b)]
            self.coherent[mask] = sum((self.books[b][COHERENT] for b in left),
                                      start=np.zeros((4, 3, 3), dtype=np.int64))

    def constant(self, state, mask):
        coarse = (state + self.coherent[mask]).min(axis=-1).argmax(axis=-1)
        if np.any(coarse != coarse[0]):
            return None
        if mask not in self.joint:
            total = np.zeros((1, 3, 3), dtype=np.int64)
            for b in ALL:
                if not mask & (1 << b):
                    total = (total[:, None] + self.books[b]).reshape(-1, 3, 3)
            self.joint[mask] = total
        labels = (state + self.joint[mask]).min(axis=-1).argmax(axis=-1)
        return int(coarse[0]) if np.all(labels == coarse[0]) else None

    def next_packet(self, state, mask):
        def priority(b):
            after = mask | (1 << b)
            stops = sum(self.constant(state + self.books[b][k], after) is not None
                        for k in COHERENT[:3])
            return stops, self.width[b], -b

        return max((b for b in ALL if not mask & (1 << b)), key=priority)

    def retrieve(self, state, read):
        mask = 0
        while True:
            action = self.constant(state, mask)
            if action is not None:
                return mask, action
            b = self.next_packet(state, mask)
            state = state + read(b)
            mask |= 1 << b


def fixed_stop(order, determined):
    mask = 0
    for b in order:
        if determined[mask] is not None:
            break
        mask |= 1 << b
    return mask


def evaluate(menu, target, available):
    free = np.rint(target[:2] * 1e6).astype(np.int64)
    incumbent = int(abs(free[..., None] - menu[:2]).sum(axis=(0, 1)).argmin())
    replies = Replies(menu[2:5], incumbent)
    base = terms(free, menu[:2], incumbent).sum(axis=(0, 1)) + catalog(menu[5], incumbent)[-1]

    def read(b):
        if not available[b]:
            return replies.books[b][-1]
        return terms(np.rint(target[2+b] * 1e6).astype(np.int64), menu[2+b], incumbent).sum(axis=0)

    adaptive, action = replies.retrieve(base, read)
    # Offline only: inspect every paid subset and check it certifies the full action.
    values = [read(b) for b in ALL]
    states = [base + sum((values[b] for b in ALL if mask & (1 << b)), start=0) for mask in range(8)]
    determined = [replies.constant(state, mask) for mask, state in enumerate(states)]
    assert all(a is None or a == action for a in determined) and determined[7] == action
    certificates = [mask for mask, a in enumerate(determined) if a is not None]
    minimum = min(mask.bit_count() for mask in certificates)
    masks = {name: fixed_stop(order, determined) for name, order in zip(ORDER_NAMES, ORDERS, strict=True)}
    masks['spread'] = fixed_stop(sorted(ALL, key=lambda b: (-replies.width[b], b)), determined)
    masks['adaptive'] = adaptive
    assert all(mask in certificates and mask.bit_count() >= minimum for mask in masks.values())
    return dict(action=action, certificates=sum(1 << m for m in certificates), minimum=minimum, **masks)


def summarize(rows):
    policies = (*ORDER_NAMES, 'spread', 'adaptive')
    frame = pd.DataFrame(rows)
    counts = {k: frame[k].map(int.bit_count) for k in policies}
    grouped = pd.DataFrame({**counts, 'minimum': frame.minimum}).groupby(frame.station).sum()
    boot = np.random.default_rng(801208).integers(len(grouped), size=(20000, len(grouped)))
    def compare(k):
        ref = grouped[k].to_numpy()
        use = grouped.adaptive.to_numpy()
        samples = 1-use[boot].sum(axis=1)/ref[boot].sum(axis=1)
        return dict(optional_saving=1-use.sum()/ref.sum(),
                    station_bootstrap_95=np.quantile(samples, [.025,.975]).tolist(),
                    stations_strictly_cheaper=int((use<ref).sum()))
    n = len(frame)
    best_fixed = min(ORDER_NAMES, key=lambda k: counts[k].sum())
    return dict(windows=n, stations=len(grouped), full=3*n, common=5*n, minimum=int(frame.minimum.sum()),
                minimum_depths=frame.minimum.value_counts().sort_index().to_dict(),
                changed_from_chronological_cost=int((counts['123']!=counts['adaptive']).sum()),
                adaptive_gate=bool(compare('123')['optional_saving'] >= .05),
                best_fixed_hindsight=best_fixed,
                adaptive_reduction={k:compare(k) for k in ('123', best_fixed, 'spread')},
                policies={k:dict(paid=int(counts[k].sum()), with_common=int(counts[k].sum()+5*n),
                                 mean_latest_slot=float(frame[k].map(int.bit_length).mean()),
                                 matches_minimum=int((counts[k]==frame.minimum).sum())) for k in policies},
                station_purchases=grouped.to_dict(orient='index'))


def main():
    manifest = json.loads((ROOT/'configs/icml/order_weather.json').read_text())
    fits = [json.loads(p.read_text())[key] for p,key in ((FIT, 'reduced_model'), (OLD, 'model'))]
    sources, rows = {}, []
    for entry in manifest['records']:
        key = entry['key']
        path = fetch(key)
        assert sha256(path.read_bytes()).hexdigest() == entry['sha256']
        with gzip.open(path, 'rt', encoding='ascii') as stream:
            fields = stream.readline().split()
        sources[key[1]] = 0
        if not set(COLUMNS).issubset(fields):
            continue
        rec, issue, valid = weather_sequence(path, *key, initial_hours=5)
        if not len(issue):
            continue
        sources[key[1]] = len(issue)
        f = np.stack((rec.persistence, forecast(restricted(rec), fits[0]), forecast(rec, fits[1])), axis=-1)
        m = np.rint(1e6*f[:,:18]).astype(np.int64).reshape(-1,6,3,3)
        for i, time in enumerate(issue):
            result = evaluate(m[i], rec.future[i].reshape(9,3), valid[i,5:8])
            rows.append(dict(station=key[1], issue=time.isoformat(), **result))
    with (OUT/'forecast_order_weather.csv.gz').open('wb') as out, gzip.GzipFile(
            filename='', mode='wb', fileobj=out, mtime=0) as gz, io.TextIOWrapper(gz, newline='') as text:
        writer = csv.DictWriter(text, rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    result = dict(sources=sources, **summarize(rows))
    (OUT/'forecast_order_weather.json').write_text(json.dumps(result, indent=2)+'\n')
    print({k:v for k,v in result.items() if k not in ('station_purchases','sources')}, flush=True)


if __name__ == '__main__':
    main()
