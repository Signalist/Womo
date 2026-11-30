"""Issue predictions for every threshold and interface before running any deployment."""
import json
from time import perf_counter
from model import (ARMS, HERE, HIST, THRESHOLDS, calibrate, crop, darcy,
                   public_policy, save, signature, simulate, volume)
from fetch_core import fetch

def prepare(arm,energy,scale,scores,selected):
    idx = HIST if arm == 'historical' else selected
    start = perf_counter()
    signals = [signature(arm,darcy.transform(energy,g),scale,idx) for g in range(8)]
    policies = [public_policy(signals,scores,target) for target in THRESHOLDS]
    elapsed = perf_counter()-start
    paths = [simulate(p,signals,scores) for p in policies]
    return dict(signals=[s.hex() for s in signals],classes=len(set(signals)), prepare_s=elapsed,
                paths=paths, worst=[max(map(len,p)) for p in paths])

def main():
    fetch()
    gate = json.loads((HERE/'development.json').read_text())
    assert gate['oracle_saving_vs_fixed'] == 0
    rows = []
    for core in ('berea','bei'):
        raw = volume(core)
        for law in ('solid','pore'):
            for section in range(32):
                material,meta = crop(raw,core,section,law)
                scale,energy,scores,seconds = calibrate(material)
                modes = {arm:prepare(arm,energy,scale,scores,gate['selected']) for arm in ARMS}
                rows.append(dict(core=core,law=law,section=section,**meta,scale=scale,scores=scores.tolist(),
                                 calibration_s=seconds,modes=modes))
    save('predictions.json',dict(thresholds=THRESHOLDS,selected=gate['selected'],rows=rows))

if __name__ == '__main__':
    main()
