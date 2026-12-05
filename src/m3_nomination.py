"""Price wrong nominations and replay alternatives on independently randomized streams."""
import json

from numba import njit
import numpy as np
import pandas as pd
from scipy.stats import beta

from m3_transfer import OUT, panel
from m4_risk import archive, trial, schedule
from m4_risk_discovery import discovery
from m4_verification import write_csv


def pilot_diagnostic(data,size):
    n = len(data.horizon)
    winner = data.scores.sum(axis=0).argmin()
    wrong = 0
    for seed in range(2060121000,2060129192):
        ids = np.random.default_rng(seed).choice(n,size=size,replace=False)
        wrong += int(data.scores[ids].sum(axis=0).argmin()!=winner)
    low = float(beta.ppf(.01,wrong,8192-wrong+1)) if wrong else 0.
    return dict(pilots=8192,paid_pilot=size,incorrect=wrong,one_sided_99_lower=low,
                mean_cost_99_lower=size+(n-size)*.95*low)


@njit
def exact_winner(floor,score,order,tolerance):
    n,k = score.shape
    state = floor.sum(axis=0)
    for depth in range(n+1):
        for a in range(k):
            certified = True
            for b in range(k):
                if a!=b and state[a,b]<=tolerance[a,b]:
                    certified = False
                    break
            if certified:
                return depth,a
        if depth<n:
            i = order[depth]
            for a in range(k):
                for b in range(k):
                    state[a,b] += score[i,b]-score[i,a]-floor[i,a,b]
    return n,np.argmin(score.sum(axis=0))


def main():
    data,_,_ = panel()
    n,k = data.scores.shape
    size = int(np.ceil(.01024*n))
    rank = np.argsort(data.scores.sum(axis=0),kind='stable')
    stats = dict(M3=pilot_diagnostic(data,size),M4=pilot_diagnostic(archive(),1024))
    tol = 1e-9+1e-10*np.abs(data.floor).sum(axis=0)
    rows = []
    for seed in range(2060129200,2060129264):
        job = ('winner',seed,'shared')
        original = next(r for r in trial(data,rank,job,size) if r['alpha']==.05)
        pilot,_,_,_,rest,*_ = schedule(data,seed,'winner','shared',pilot_size=size)
        stream = np.r_[pilot,rest]
        depth,winner = exact_winner(data.floor,data.scores,stream,tol)
        assert winner==rank[0]
        anytime = min(depth,original['series'])
        for method,paid in [('nomination',original['series']),('any_exact',anytime)]:
            exact_first = method=='any_exact' and depth<=original['series']
            correct = bool(exact_first or original['correct'])
            rows.append(dict(seed=seed,method=method,series=paid,targets=int(data.horizon[stream[:paid]].sum()),
                             correct=correct,exact_first=exact_first,pilot_correct=original['pilot_correct']))
        other = next(r for r in discovery(data,rank,seed) if r['method']=='neighbors' and r['task']=='winner' and r['alpha']==.05)
        rows.append(dict(seed=seed,method='discovery',series=other['series'],targets=other['targets'],
                         correct=other['correct'],exact_first=None,pilot_correct=None))
    frame = pd.DataFrame(rows)
    write_csv(OUT/'m3_nomination_trials.csv.gz',frame)
    summary = {m:dict(mean_series=float(g.series.mean()),median_series=float(g.series.median()),
                      mean_targets=float(g.targets.mean()),wrong=int((~g.correct).sum()),
                      minimum=int(g.series.min()),maximum=int(g.series.max()),seeds=len(g))
               for m,g in frame.groupby('method')}
    wide = frame.pivot(index='seed',columns='method',values='series')
    ci = {}
    for other in ('any_exact','discovery'):
        delta = (wide.nomination-wide[other]).to_numpy()
        draws = np.random.default_rng(65322).choice(delta,size=(20000,len(delta)))
        ci[other] = dict(mean_saving=float(delta.mean()),paired_interval=np.quantile(draws.mean(axis=1),[.025,.975]).tolist())
    outcome = dict(pilot_diagnostics=stats,followup=summary,paired_vs_nomination=ci,
                   any_exact_first=int(frame[frame.method=='any_exact'].exact_first.sum()))
    (OUT/'m3_nomination.json').write_text(json.dumps(outcome,indent=2)+'\n')
    print(outcome,flush=True)


if __name__=='__main__':
    main()
