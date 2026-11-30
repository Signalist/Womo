"""Same one-byte judgment from direct defect solves or a calibrated spatial read."""
import hashlib
import json
import multiprocessing as mp
import socket
import sys
from pathlib import Path
from time import perf_counter
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'readout'))
from model import (HIST, MASKS, THRESHOLDS, calibrate, crop, darcy, public_policy, signature, volume)
from deploy import receive

ARMS = ('edge_first','corner_first','pooled','historical','selected','full')
SELECTED = json.loads((HERE.parent/'readout/development.json').read_text())['selected']

def material_at(raw,core,index):
    offset = 5 if core=='berea' else 10
    material,meta = crop(raw[offset:],core,index,'solid')
    meta['zyx'][0] += offset
    return material,meta

def write(name,data):
    path = HERE/name
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(data,separators=(',',':'),allow_nan=False)+'\n')
    temp.replace(path)

def prepare(material):
    start = perf_counter()
    direct_scale = darcy.solve(material)[0]
    direct_s = perf_counter()-start
    scale,en,scores,calibration_s = calibrate(material)
    policies,setup,templates = {},{},{}

    for arm in ARMS[2:]:
        start = perf_counter()
        idx = HIST if arm=='historical' else SELECTED
        signals = [signature(arm,darcy.transform(en,g),scale,idx) for g in range(8)]
        encode_s = perf_counter()-start
        policies[arm] = []
        per_target = []
        for target in THRESHOLDS:
            start = perf_counter()
            yes = scores.max(axis=1)<=target
            if np.all(yes==yes[0]):
                policy = bool(yes[0])
            else:
                policy = public_policy(signals,scores,target)
            policies[arm].append(policy)
            per_target.append(perf_counter()-start)
        setup[arm] = dict(signatures_s=encode_s,thresholds_s=per_target)
        templates[arm] = [s.hex() for s in signals]
    record = dict(scale=scale,direct_scale=direct_scale,direct_calibration_s=direct_s,
                  library_s=calibration_s,scores=scores.tolist(),setup=setup,templates=templates)
    return policies,record

def judge(arm,t,installed,policies,public):
    path = []
    if arm in ARMS[:2]:
        first = ARMS.index(arm)
        for action in (first,1-first):
            c = darcy.solve(installed*np.where(MASKS[action],.18,1.))[0]/public['direct_scale']
            path.append([action,c])
            if c>THRESHOLDS[t]:
                return False,0,path,None
        return True,0,path,None
    policy = policies[arm][t]
    if isinstance(policy,bool):
        return policy,0,path,None
    _,en = darcy.solve(installed)
    sig = signature(arm,en,public['scale'],HIST if arm=='historical' else SELECTED)
    node = policy[sig]
    while isinstance(node,tuple):
        action,children = node
        c = darcy.solve(installed*np.where(MASKS[action],.18,1.))[0]/public['scale']
        path.append([action,c])
        node = children[int(darcy.quantize(c))]
    return node,1,path,sig

def provider(sock,parent,telemetry,material):
    parent.close()
    sock.sendall(b'R')
    policies,public = prepare(material)
    sock.sendall(b'C')
    log = []
    while True:
        op,t = receive(sock,2)
        if op==255:
            break
        if op==254:
            installed = darcy.transform(material,t)
            sock.sendall(b'R')
            continue
        value,nominal,path,sig = judge(ARMS[op],t,installed,policies,public)
        sock.sendall(bytes([value]))
        digest = hashlib.sha256(sig).hexdigest()[:16] if sig is not None else None
        log.append([nominal,path,digest])
    telemetry.send((public,log))
    telemetry.close()
    sock.close()

def measure(material,random):
    ctx = mp.get_context('fork')
    start = perf_counter()
    left,right = socket.socketpair()
    read,send = ctx.Pipe(duplex=False)
    child = ctx.Process(target=provider,args=(right,left,send,material))
    child.start()
    right.close()
    send.close()
    try:
        assert receive(left,1)==b'R'
        startup = perf_counter()-start
        assert receive(left,1)==b'C'
        records = []
        for g in range(8):
            left.sendall(bytes([254,g]))
            assert receive(left,1)==b'R'
            for t in range(len(THRESHOLDS)):
                for i in random.permutation(len(ARMS)):
                    frame = bytes([i,t])
                    start = perf_counter()
                    left.sendall(frame)
                    verdict = receive(left,1)[0]
                    online = perf_counter()-start
                    records.append([g,t,int(i),verdict,online])
        left.sendall(bytes([255,0]))
        public,log = read.recv()
        child.join()
        assert child.exitcode==0
    finally:
        left.close()
        read.close()
        if child.is_alive():
            child.terminate()
        child.join()
    assert len(records)==len(log)
    for r,trace in zip(records,log,strict=True):
        r.extend(trace)
    return public,records,startup

def main():
    rows = []
    evaluator = darcy.Audit()
    random = np.random.default_rng(209511)
    for core in ('berea','bei'):
        raw = volume(core)
        for section in range(32):
            a,meta = material_at(raw,core,section)
            public,records,startup = measure(a,random)
            scale = evaluator.score(a)
            truth = np.array([[evaluator.score(darcy.transform(a,g)*np.where(m,.18,1.))/scale
                               for m in MASKS] for g in range(8)])
            np.testing.assert_allclose(truth,public['scores'],atol=1e-11,rtol=0)
            for g,t,i,verdict,online,nominal,path,sig in records:
                assert bool(verdict)==(truth[g].max()<=THRESHOLDS[t])
                assert abs(truth[g].max()-THRESHOLDS[t])>1e-11
                for j,c in path:
                    assert abs(c-truth[g,j])<1e-11
            rows.append(dict(core=core,section=section,**meta,**public,records=records,
                             audited=truth.tolist(),startup_s=startup))
        print(core,len(rows),flush=True)
    write('service.json',dict(arms=ARMS,thresholds=THRESHOLDS,seed=209511,
          fields=['orientation','threshold','arm','verdict','online_s','paid_nominal','member_path','signature_hash'],rows=rows))

if __name__=='__main__':
    main()
