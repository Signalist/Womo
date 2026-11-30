"""Forecast and physically replay the complete nine-specimen digital-error panel."""
import argparse
import hashlib
import json
from time import perf_counter
import numpy as np
from select_mask import HERE
from fetch_panel import CACHE
from model import HIST,MASKS,POSITIONS,THRESHOLDS,calibrate,darcy
from precision import worst

RADII=(0,10,100,1000)
def load(name):
    return json.loads((HERE/(name+'.json')).read_text())

def save(name,data):
    path=HERE/(name+'.json')
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,separators=(',',':'),allow_nan=False)+'\n')
    tmp.replace(path)

def specimen(info,i):
    d,h,w=info['shape_zyx']
    block=max(1,int(np.floor(342/(16*info['pitch_um'])+.5)))
    side=16*block
    z=int(np.floor((i+.5)*d/16))
    y=min(h-side,max(0,int(np.floor(((i//4)+.5)*h/4-side/2))))
    x=min(w-side,max(0,int(np.floor(((i%4)+.5)*w/4-side/2))))
    raw=np.memmap(CACHE/(info['id']+'.raw'),mode='r',shape=(d,h,w),dtype='u1')
    cut=raw[z,y:y+side,x:x+side]
    m=.2+1.8*(cut==info['solid']).reshape(16,block,16,block).mean(axis=(1,3))
    return m,dict(zyx=[z,y,x],block=block,sha256=hashlib.sha256(cut.tobytes()).hexdigest())

def extra(en,scale,idx):
    return int(darcy.quantize(en.ravel()[list(POSITIONS[idx])].sum()/scale))

def predict():
    selected=load('selection')
    names=dict(east=HIST,noiseless=24,decision=selected['decision'],identity=selected['identity'])
    unique=list(dict.fromkeys(names.values()))
    rows=[]
    for info in load('images'):
        for i in range(16):
            mat,meta=specimen(info,i)
            scale,en,scores,elapsed=calibrate(mat)
            modes={}
            for idx in unique:
                start=perf_counter()
                signals=[extra(darcy.transform(en,g),scale,idx) for g in range(8)]
                setup=perf_counter()-start
                tasks=[]
                for target in THRESHOLDS:
                    yes=scores.max(axis=1)<=target
                    results=[worst(signals,d,darcy.quantize(scores),yes) for d in RADII]
                    tasks.append(dict(worst=[r[0] for r in results],
                                      witness_y=[y for y,path in results[RADII.index(100)][1]]))
                modes[idx]=dict(signals=signals,setup_s=setup,tasks=tasks)
            rows.append(dict(id=info['id'],i=i,**meta,scale=scale,scores=scores.tolist(),calibration_s=elapsed,modes=modes))
    save('predictions',dict(arms=names,radii=RADII,thresholds=THRESHOLDS,rows=rows))

def classify(mat,idx,delta,scale,codes,values,labels,plan):
    """Public policy receives a corrupted scalar, never the hidden orientation."""
    if np.all(labels==labels[0]):
        return bool(labels[0]),0,None,[]
    _,en=darcy.solve(mat)
    observed=extra(en,scale,idx)+delta
    group=tuple(j for j,v in enumerate(values) if abs(v-observed)<=100)
    path=[]
    while (action:=plan(group)[1]) is not None:
        c,_=darcy.solve(mat*np.where(MASKS[action],.18,1.))
        received=int(darcy.quantize(c/scale))
        path.append([action,received])
        group=tuple(j for j in group if codes[j,action]==received)
    return bool(labels[group[0]]),1,observed,path

def replay():
    pkg=load('predictions')
    info={r['id']:r for r in load('images')}
    rows=[]
    rng=np.random.default_rng(209513)
    evaluator=darcy.Audit()
    for row in pkg['rows']:
        mat,meta=specimen(info[row['id']],row['i'])
        assert meta['sha256']==row['sha256']
        scale,en,scores,cal_s=calibrate(mat)
        np.testing.assert_allclose(scores,row['scores'],atol=1e-12,rtol=0)
        codes=darcy.quantize(scores)
        setup,plans,signals={},{},{}
        for key,frozen in row['modes'].items():
            idx=int(key)
            start=perf_counter()
            signals[key]=[extra(darcy.transform(en,g),scale,idx) for g in range(8)]
            assert signals[key]==frozen['signals']
            plans[key]=[]
            for t in THRESHOLDS:
                plan=darcy.planner(codes,tuple(scores.max(axis=1)<=t))
                # At most 2*8 interval endpoints create all possible classes.
                for y in {c+a for c in signals[key] for a in (-100,101)}:
                    possible=tuple(j for j,c in enumerate(signals[key]) if abs(y-c)<=100)
                    if possible:
                        plan(possible)
                plans[key].append(plan)
            setup[key]=perf_counter()-start
        records=[]
        truths=[]
        for g in range(8):
            ag=darcy.transform(mat,g)
            truth=[evaluator.score(ag)/scale]+[evaluator.score(ag*np.where(m,.18,1.))/scale for m in MASKS]
            np.testing.assert_allclose(truth,[1,*scores[g]],atol=1e-11,rtol=0)
            truths.append(truth)
            for t,target in enumerate(THRESHOLDS):
                assert abs(max(truth[1:])-target)>1e-11
                labels=scores.max(axis=1)<=target
                for key in rng.permutation(list(row['modes'])).tolist():
                    task=row['modes'][key]['tasks'][t]
                    y=task['witness_y'][g]
                    shift=y-signals[key][g]
                    assert abs(shift)<=100
                    start=perf_counter()
                    yes,n,observed,path=classify(ag,int(key),shift,scale,codes,signals[key],labels,plans[key][t])
                    seconds=perf_counter()-start
                    assert (observed==y or n==0) and yes==(max(truth[1:])<=target)
                    assert len(path)==task['worst'][RADII.index(100)][g]
                    records.append([g,t,int(key),yes,n,observed,path,seconds])
        rows.append(dict(id=row['id'],i=row['i'],calibration_s=cal_s,setup_s=setup,audit=truths,records=records))
    save('deployments',dict(prediction_sha256=hashlib.sha256((HERE/'predictions.json').read_bytes()).hexdigest(),
                            physical_radius=100,rows=rows))
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['predict','replay'])
    if parser.parse_args().stage=='predict':
        predict()
    else:
        replay()
