"""Describe ranking error, initial response vs later effort, seed and support variability."""
import csv,json
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
from study import save_json
from evaluate import boot_stats,RANKS

def spearman(a,b):
    a,b=rankdata(a),rankdata(b)
    if a.std()==0 or b.std()==0:
        return None
    return float(np.corrcoef(a,b)[0,1])

def main():
    metrics=json.loads(Path('results/test_endpoints.json').read_text())
    scores=json.loads(Path('results/test_scores.json').read_text())
    chosen=json.loads(Path('configs/selection.json').read_text())['winner']
    focus=['r0','fine_free','fine_paid',chosen,'coarse_score','response0','forward0','scalar0','hermite0','downstream','hindsight']
    rates={}
    rank_rows=[]
    group={}
    for key,sc in scores.items():
        row=json.loads(Path('runs/test/'+key+'.json').read_text())
        group[key]=row['support']
        bs=[row['branch'][k] for k in RANKS]
        J=np.array([b['J0'] for b in bs])
        steps=np.array([b['n'] for b in bs])
        anchor=row['branch']['uniform']['J0']
        for method,s in sc.items():
            p=np.asarray(s['prediction'])
            if method.startswith(('response','forward','hermite')):
                p=p+anchor
            i=s['index']
            rank_rows.append(dict(seed=int(key),method=method,index=i,exact_top=int(i==J.argmin()),
                rho_initial=spearman(p,J),rho_steps=spearman(p,steps),attains_fastest=int(steps[i]==steps.min()),
                J0_regret=float(J[i]/J.min()-1),actual_gain=float(1-J[i]/anchor),
                gain_error=None if method=='downstream' else float((J[i]-p[i])/anchor),
                relative_mae=None if method=='downstream' else float((abs(p-J)/J).mean()),
                initial_path_feasible=bool(np.load(Path('runs/test')/(key+'.npz'))[RANKS[i]+'_valid'][0])))
    with open('results/ranks.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rank_rows[0])
        w.writeheader()
        w.writerows(rank_rows)
    summary={}
    for n in scores[next(iter(scores))]:
        rows=[r for r in rank_rows if r['method']==n]
        summary[n]={}
        for col in ['exact_top','rho_initial','rho_steps','attains_fastest','J0_regret','actual_gain','gain_error','relative_mae','initial_path_feasible']:
            vals=[r[col] for r in rows if r[col] is not None]
            summary[n][col]={'n':len(vals),'mean':float(np.mean(vals)) if vals else None}
    for support in sorted(set(group.values())):
        keys=[k for k in group if group[k]==support]
        rates[str(support)]=dict(n=len(keys),methods={n:boot_stats(metrics,keys,n) for n in focus})
    save_json('results/subgroups.json',rates)
    save_json('results/rank_summary.json',summary)

if __name__=='__main__':
    main()
