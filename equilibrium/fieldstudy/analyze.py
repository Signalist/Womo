"""Recompute conditional, paired workload effects, keeping specimens and facilities separate."""
from pathlib import Path
import argparse
import json
import numpy as np
from volumes import HERE,NAMES


def read(p):return json.loads(p.read_text())


def effects(x,y,idx):
    x,y=np.asarray(x),np.asarray(y)
    point=1-y.mean()/x.mean()
    ci=np.percentile(1-y[idx].mean(1)/x[idx].mean(1),[2.5,97.5])
    return [float(point),*map(float,ci)]


def timed(records):
    n=len(records)
    ix=np.random.default_rng(72891).integers(n,size=(5000,n))
    base=[r['full']['seconds'] for r in records]
    out={}
    for key in records[0]:
        arm=[r[key] for r in records]
        t=[a['seconds'] for a in arm]
        d=dict(mean_ms=1000*np.mean(t),received_B=np.mean([a['received'] for a in arm]),
               sent_B=np.mean([a['sent'] for a in arm]),gain=effects(base,t,ix))
        if 'trace' in arm[0]:
            d.update(hits=sum(bool(v['trace'][-1]['yes']) for v in arm),
                     calls=np.mean([v['calls'] for v in arm]),
                     solves=np.mean([sum(len(p['diag']['ids']) for p in v['trace']) for v in arm]))
        if 'steps' in arm[0]:
            d.update(hits=sum(bool(v['steps'][-1]['yes']) for v in arm),
                     coarse=np.mean([v['coarse'] for v in arm]),fine=np.mean([v['fine'] for v in arm]),
                     values=np.mean([v['values'] for v in arm]))
        out[key]=d
    return out


def summarize(root):
    out={}
    for release in ('runs','published'):
        out[release]={}
        for name in NAMES:
            out[release][name]={k:timed(read(root/release/(name+'_'+k+'.json'))) for k in ('locations','searches')}
    out['steel']={file:timed([r['methods'] for r in read(root/(file+'.json'))['rows']])
                  for file in ('steel','steel_loaded')}
    a=read(root/'audit.json')
    out['scale']={}
    for name,rows in a.items():
        scores=np.array([r['scores'] for r in rows['rows']])
        large=np.array([r['parent'] for r in rows['rows']])
        out['scale'][name]=dict(mean20=scores.mean(),mean40=large.mean(),zeros20=int((scores<1e-10).sum()),
                             zeros40=int((large<1e-10).sum()),**read(root/'scale.json')[name])
    flow=read(root/'fluid'/'observations.json')
    fluid={}
    for st in ['in_dist','out_dist','all']:
        rows=[c for c in flow['wake'] if st=='all' or c['stratum']==st]
        clips=[p for c in rows for p in c['clips']]
        fluid['wake_'+st]=dict(conditions=len(rows),clips=len(clips),
             coarse_matches=sum(c['max_roi']==c['mean_only_roi'] for c in clips),certified=sum(c['certified'] for c in clips),
             first_stable=sum(r['clips'][0]['max_roi']==r['clips'][-1]['max_roi'] for r in rows),
             last_fraction=np.mean([r['first_on_last'] for r in rows]))
    fluid['active']={}
    for re in sorted({r['re'] for r in flow['control']}):
        cases=[r for r in flow['control'] if r['re']==re]
        vals=np.array([[t['energy'] for t in r['intervals']] for r in cases]);a,b=vals.argmin(0)
        fluid['active'][re]=dict(frequencies=[r['hz'] for r in cases],chosen=cases[a]['hz'],late_best=cases[b]['hz'],
                                late_gain_vs_lowest=1-vals[a,1]/vals[0,1],late_regret=vals[a,1]/vals[b,1]-1,
                                runner_up_gap=np.sort(vals[:,1])[1]/vals[b,1]-1,values=vals.tolist())
    fluid['convection']={}
    for c in flow['convection']:
        groups=c['groups']
        fluid['convection'][c['env']]=dict(n=len(groups),exact_matches=sum(g['projected']==g['native'] for g in groups),
              coarse_matches=sum(g['mean_only']==g['native'] for g in groups),certified=sum(g['certified'] for g in groups),
              max_relative_projection_error=max(abs(x-y)/max(abs(y),1e-14) for g in groups for x,y in zip(g['score'],g['truth'])),
              refined_rel=(abs(np.asarray(c['refined'])-c['paired_native'])/np.maximum(abs(np.array(c['refined'])),1e-14)).tolist(),
              dedalus_17_relative=abs(c['independent_dedalus_17']-c['native_17'])/abs(c['independent_dedalus_17']))
    tcp=read(root/'fluid'/'tcp.json')['rows']
    # Descriptive timings only. Neighboring windows share conditions and actuator runs.
    fluid['tcp']={kind:{m:{key:np.mean([r['methods'][m][col]*factor for r in tcp if r['kind']==kind])
                           for key,col,factor in [('ms','seconds',1000),('reply_B','received',1),('request_B','sent',1)]}
                         for m in ('full','compact','hosted')} for kind in ('wake','control','convection')}
    out['fluid']=fluid
    return out


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--input',type=Path,default=HERE)
    print(json.dumps(summarize(p.parse_args().input),allow_nan=False,indent=2))
