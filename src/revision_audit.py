"""Reintegrate all new action logs and verify the matched policy controls."""
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json

import numpy as np
import pandas as pd

from innovation_control import COUNT, FRESH
from matched_audit import replay_executions
from matched_control import OUT, SPLITS
from matched_neural_control import SEEDS
from pendulum_control import FIRST as P_FIRST, COUNT as P_COUNT, POLICIES
from pendulum_model import scenario
from world import SYSTEMS


def replay_pde(job):
    cohort,split,system=job
    raw=pd.read_csv(OUT/f"innovation_{cohort}.csv.gz")
    d=raw[(raw.split==split)&(raw.system==system)]
    policies={"self"} if cohort=="original" else {"self","blind","observed"}
    start=SPLITS[split][0] if cohort=="original" else FRESH[split]
    ids=np.arange(start,start+COUNT)
    assert set(d.id)==set(ids) and set(d.seed)==set(SEEDS)
    assert set(d.policy)==policies and set(d.layout)=={"locked","crossed","random"}
    assert len(d)==COUNT*len(SEEDS)*len(policies)*3
    assert not d.duplicated(["id","seed","layout","policy"]).any()
    worst=replay_executions(d,split,system,ids)
    return dict(cohort=cohort,split=split,system=system,executions=len(d),max_error=worst,
                timeouts=int(d.timeouts.sum()))


def pendulum():
    raw=pd.read_csv(OUT/"pendulum_control.csv.gz")
    ids=np.arange(P_FIRST,P_FIRST+P_COUNT)
    assert set(raw.id)==set(ids) and set(raw.seed)==set(SEEDS) and set(raw.policy)==set(POLICIES)
    assert len(raw)==P_COUNT*len(SEEDS)*len(POLICIES)*2
    assert not raw.duplicated(["id","seed","layout","policy"]).any()
    origin=raw.proposed.map(lambda words:tuple(json.loads(words)[0]))
    executed=raw.actions.map(lambda words:tuple(json.loads(words)))
    blind=raw.policy.eq("blind") & raw.timeouts.eq(0)
    constant=raw.policy.eq("constant")
    assert (executed[blind]==origin[blind]).all()
    assert executed[constant].map(lambda word:len(set(word))==1).all()
    initial=raw[~constant].assign(origin=origin[~constant])
    assert initial.groupby(["id","seed","layout"]).origin.nunique().eq(1).all()
    states=np.stack([np.random.default_rng(int(i)).uniform([-np.pi,-1.],[np.pi,1.]) for i in ids])
    previous=np.stack([scenario(int(i))[0] for i in ids])
    def propagate(theta,omega,u):
        # Native default parameters g=10, m=l=1, dt=.05 and velocity cap 8.
        omega=np.clip(omega+.05*(15*np.sin(theta)+3*u),-8,8)
        return theta+.05*omega,omega
    angle,velocity=states.T
    for u in previous.T:angle,velocity=propagate(angle,velocity,u)
    worst=0.
    for _,group in raw.groupby(["seed","layout","policy"]):
        g=group.set_index("id").loc[ids]
        words=np.stack(g.actions.map(json.loads))
        assert np.isin(words,[-2,-1,0,1,2]).all()
        theta,omega=angle.copy(),velocity.copy()
        cost=np.zeros(P_COUNT)
        for u in np.repeat(words,4,axis=1).T:
            cost+=((theta+np.pi)%(2*np.pi)-np.pi)**2 + .1*omega**2 + .001*u**2
            theta,omega=propagate(theta,omega,u)
        worst=max(worst,float(np.max(np.abs(cost-g.J))))
    assert worst<1e-9,worst
    return dict(executions=len(raw),max_error=worst,timeouts=int(raw.timeouts.sum()),
                blind_words_checked=int(blind.sum()),constant_words_checked=int(constant.sum()))


if __name__=="__main__":
    jobs=product(("original","fresh"),FRESH,SYSTEMS)
    with ProcessPoolExecutor(6) as pool: rows=list(pool.map(replay_pde,jobs))
    record=dict(pde=rows,pendulum=pendulum())
    (OUT/"revision_replay.json").write_text(json.dumps(record,indent=2)+"\n")
