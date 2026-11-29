"""Input-only selective prediction on a fixed simulation archive and direct solver replay."""
import csv
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import beta
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

cfg=json.loads(Path('config.json').read_text())
womo=Path(__file__).resolve().parents[1]
corpus=(womo/cfg['corpus']).resolve()
folder=corpus/'experiments/surrogate'
sys.path.insert(0,str(corpus.parent))
os.environ['NUMBA_CACHE_DIR']=str(Path('jit_cache').resolve())
from v14_200khz_200ms.dataio import load_sim
from v14_200khz_200ms.experiments.surrogate.selected import load_surrogate
from v14_200khz_200ms.experiments.surrogate.audit_predictor import metrics

def read(name):
    rows=json.loads((folder/name).read_text())['rows']
    ids=np.array([r['id'] for r in rows])
    assert len(set(ids))==len(ids)==1000
    severity=np.array([np.max(np.array(r['predictor_metrics'])/cfg['limits']) for r in rows])
    assert np.array_equal(severity<=1,[r['predictor_pass'] for r in rows])
    return rows,ids,severity

def cutoff(scores,bad,target):
    values=np.unique(scores)
    counts=np.array([(scores<=s).sum() for s in values])
    failures=np.array([bad[scores<=s].sum() for s in values])
    ok=failures<=target*counts
    return float(values[ok][-1]) if ok.any() else -np.inf

def main():
    vr,vi,vy=read('FINE_EVENT_VALIDATION.json')
    tr,ti,ty=read('FINE_EVENT_TEST.json')
    with np.load(corpus/'data/sim/plan.npz') as p:
        q=p['q11'];fams=p['family'];split=p['split']; ids=p['sample_id']
    assert np.array_equal(ids,np.arange(len(ids)))
    assert (split[vi]==1).all() and (split[ti]==2).all()
    assert len(np.unique(q[np.r_[vi,ti]],axis=0))==2000
    rng=np.random.default_rng(cfg['seed'])
    train,cal=np.split(rng.permutation(len(vi)),[cfg['n_fit']])
    Path('split.json').write_text(json.dumps(dict(fit=vi[train].tolist(),calibration=vi[cal].tolist(),test=ti.tolist())))
    fit_ids=vi[train];cal_ids=vi[cal]
    features=np.column_stack([q,np.sin(q[:,2]),np.cos(q[:,2]),np.sin(q[:,3]*2*np.pi),np.cos(q[:,3]*2*np.pi),abs(q[:,6]),abs(q[:,8])])
    models={'ridge':make_pipeline(StandardScaler(),Ridge(alpha=1.0)),'tree':ExtraTreesRegressor(**cfg['tree'],random_state=cfg['seed'],n_jobs=1)}
    center=np.median(q[fit_ids,4])
    fn={'simple':lambda ix:np.abs(q[ix,4]-center)}
    for name,model in models.items():
        model.fit(features[fit_ids],vy[train])
        fn[name]=lambda ix,m=model:m.predict(features[ix])
    routes={'all':np.ones(len(ti),bool),'fallback_only':np.zeros(len(ti),bool),'archived_gate':np.array([r['route']=='predictor' for r in tr])}
    thresholds={}
    for name,score in fn.items():
        cs=score(cal_ids);ts=score(ti)
        for target in cfg['risk_targets']:
            cut=cutoff(cs,vy[cal]>1,target)
            key=f'{name}_{target}'; routes[key]=ts<=cut
            thresholds[key]=float(cut) if np.isfinite(cut) else None
        if name=='tree':
            rank=int(np.ceil((len(cs)+1)*(1-cfg['conformal_alpha'])))
            radius=np.sort(vy[cal]-cs)[rank-1]
            routes['tree_split_upper']=ts+radius<=1
            thresholds['tree_split_upper']=radius
    cal_bad=np.array([not r['calculator_pass'] for r in tr])
    stats=[]
    for name,accept in routes.items():
        a=int(accept.sum());bad=int((accept&(ty>1)).sum())
        stats.append(dict(rule=name,admitted=a,total=len(ti),false_admit=bad,conditional_risk=bad/a if a else None,observational_cp95_upper=float(beta.ppf(.95,bad+1,a-bad)) if a>bad else None,fail_after_fallback=int(bad+(~accept&cal_bad).sum()),fallback_calls=int((~accept).sum())))
    with open('rows.csv','w') as out:
        w=csv.writer(out);w.writerow(['id','family','max_error_ratio','calc_bad',*routes])
        for j,i in enumerate(ti):w.writerow([i,fams[i],ty[j],int(cal_bad[j]),*[int(a[j]) for a in routes.values()]])
    replay_idx=np.concatenate([rng.choice(np.where(fams[ti]==f)[0],cfg['replay_per_action_family'],replace=False) for f in np.unique(fams[ti])])
    api=load_surrogate();z=load_sim(ti[replay_idx[0]])
    api.predictor.predict(z['q11']);api.calculator.calculate(z['q11']);api.judger.admit(z['q11']);fn['tree']([ti[replay_idx[0]]])
    clocks={k:[] for k in ('incumbent','tree_0.05','simple_0.05','calculator')}
    replay=[]
    for j in replay_idx:
        i=int(ti[j]);z=load_sim(i);q0=z['q11']
        assert np.array_equal(q0,q[i])
        actual=metrics(q0,z['waveform'],api.predictor.predict(q0),200000)
        delta=np.max(abs(actual-np.array(tr[j]['predictor_metrics'])))
        for key in rng.permutation(list(clocks)):
            t0=time.perf_counter_ns()
            if key=='incumbent':
                wave,route=api.calculate(q0)
                assert (route=='predictor')==routes['archived_gate'][j]
            elif key=='calculator':wave=api.calculator.calculate(q0)
            else:
                if key=='simple_0.05':score=abs(q0[4]-center)
                else:
                    feature=np.r_[q0,np.sin(q0[2]),np.cos(q0[2]),np.sin(q0[3]*2*np.pi),np.cos(q0[3]*2*np.pi),abs(q0[6]),abs(q0[8])]
                    score=models['tree'].predict(feature[None])[0]
                use=thresholds[key] is not None and score<=thresholds[key]
                wave=api.predictor.predict(q0) if use else api.calculator.calculate(q0)
                assert use==routes[key][j]
            clocks[key].append((time.perf_counter_ns()-t0)/1e6)
        replay.append(dict(id=i,delta_max=float(delta),admission_label_agrees=bool((max(actual/cfg['limits'])<=1)==tr[j]['predictor_pass'])))
    Path('replay.json').write_text(json.dumps({'samples':replay,'ms':clocks},indent=2))
    hashed=[folder/'predictor_fine.npz',folder/'judger_fine_dual_budget.npz',folder/'FINE_EVENT_VALIDATION.json',folder/'FINE_EVENT_TEST.json',corpus/'data/sim/plan.npz',corpus/'DATASET_FREEZE.json']
    result=dict(rules=stats,thresholds=thresholds,replay_n=len(replay),replay_max_metric_delta=max(r['delta_max'] for r in replay),replay_label_mismatches=sum(not r['admission_label_agrees'] for r in replay),mean_ms={k:np.mean(v) for k,v in clocks.items()},p95_ms={k:np.quantile(v,.95) for k,v in clocks.items()},hashes={str(p.relative_to(corpus)):hashlib.sha256(p.read_bytes()).hexdigest() for p in hashed})
    Path('result.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
if __name__=='__main__':main()
