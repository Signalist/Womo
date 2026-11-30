"""Run the frozen exhaustive development selection before opening held PDE results."""
import json
import socket
from time import perf_counter
import numpy as np
from model import (HERE, POSITIONS, CARDINAL, HIST, THRESHOLDS, calibrate, crop, darcy,
                   public_policy, read_codes, save, signature, simulate, volume)

def main():
    start = perf_counter()
    raw = volume('berea')
    old = json.loads((HERE.parent/'decision/darcy.json').read_text())
    total_worst = np.zeros(len(POSITIONS),int)
    total_member = np.zeros_like(total_worst)
    stored = []
    risk = []
    extraction = []
    members = []
    prep_seconds = 0.
    for row in old:
        a, meta = crop(raw,'berea',row['id'],'solid')
        assert meta['sha256'] == row['crop_sha256']
        scale,en,scores,cal_s = calibrate(a)
        np.testing.assert_allclose(scores,row['actions'],atol=1e-12,rtol=0)
        risk.extend(scores.max(axis=1))
        tic = perf_counter()
        signals = read_codes(en,scale)
        assert signals[HIST].tolist() == row['nominal_split']
        assert len({signature('pooled',darcy.transform(en,g),scale,HIST) for g in range(8)}) == 1
        bits = (signals[:,:,None] == signals[:,None,:]) @ (1 << np.arange(8))
        classes, position_class = np.unique(bits,axis=0,return_inverse=True)
        prep_seconds += perf_counter()-tic
        for task in row['thresholds']:
            candidates = []
            for labels in classes:
                policy = public_policy(labels,scores,task['target'])
                candidates.append([len(path) for path in simulate(policy,labels,scores)])
            paths = np.array(candidates)
            worst = paths.max(axis=1)[position_class]
            count = paths.sum(axis=1)[position_class]
            total_worst += worst
            total_member += count
            best = int(np.argmin(worst))
            oracle = int(np.argmin(count))
            assert paths[position_class[HIST]].tolist() == [len(path) for path in task['policies']['split']['paths']]
            stored.append((dict(section=row['id'], target=task['target'],
                                pooled=[len(p) for p in task['policies']['pooled']['paths']],
                                minimax_id=best, min_total_id=oracle), paths,position_class))
        for _ in range(8):
            tic = perf_counter()
            signature('historical',en,scale,HIST)
            extraction.append(perf_counter()-tic)
            tic = perf_counter()
            darcy.solve(a*np.where(darcy.masks()[0],.18,1.))
            members.append(perf_counter()-tic)
    np.testing.assert_array_equal(np.round(np.quantile(risk,[.1,.3,.5,.7,.9]),6),THRESHOLDS)
    selected = int(np.argmin(total_worst))
    card = min(CARDINAL,key=lambda i:(total_worst[i],i))
    tasks = []
    for r,paths,pc in stored:
        for key,i in [('historical',HIST),('selected',selected),('cardinal',card),
                      ('minimax',r['minimax_id']),('min_total',r['min_total_id'])]:
            r[key] = paths[pc[i]].tolist()
        tasks.append(r)
    totals = {key:sum(sum(r[key]) for r in tasks)
              for key in ('pooled','historical','selected','cardinal','minimax','min_total')}
    left,right = socket.socketpair()
    tic = perf_counter()
    for _ in range(2048):
        left.sendall(b'x')
        right.recv(1)
        right.sendall(b'xxxx')
        left.recv(4)
    transport = (perf_counter()-tic)/2048
    left.close()
    right.close()
    assert totals['pooled']==1008 and totals['historical']==88 and len(tasks)==180
    gain = totals['selected']-totals['min_total']
    data = dict(selected=selected, cells=POSITIONS[selected], historical=HIST, cardinal=card, totals=totals,
                tasks=tasks, aggregate=[[i,int(total_worst[i]),int(total_member[i])] for i in range(len(POSITIONS))],
                oracle_saving_vs_fixed=gain, thresholds=THRESHOLDS, nominal_and_defect_calibrations=32*9,
                timed_extra_member_calls=len(members), member_mean_s=float(np.mean(members)),
                pooled_plus_one_pack_mean_s=float(np.mean(extraction)), local_roundtrip_s=transport,
                full_candidate_preprocessing_s=prep_seconds, selection_wall_s=perf_counter()-start)
    if gain != 0:
        raise RuntimeError("Positive oracle saving requires the protocol's measured incremental cost gate")
    data['adaptive']='closed at zero attainable incremental member savings'
    save('development.json',data)
    print({k:data[k] for k in ('selected','cells','historical','cardinal','totals','adaptive','selection_wall_s')})

if __name__ == '__main__':
    main()
