"""Replay the new initial drives and all held-out selected words without an observer."""
from concurrent.futures import ProcessPoolExecutor
import json
import numpy as np
import pandas as pd

from branches import spectral_step
from matched_control import ALPHABET, OUT
from world import N, advance, forcing, grid, parameters


def replay(job):
    split,system,order = job
    table = pd.read_csv(OUT/"aperiodic.csv.gz")
    d = table[(table.split==split)&(table.system==system)&(table.order==order)]
    start = 170000 if split=="fd" else 172000
    ids = np.arange(start,start+256)
    n = 128 if split=="fd" else 96
    assert set(d.id)==set(ids) and len(d)==len(ids)*6 and set(d.layout)=={"locked","crossed"}
    assert not d.duplicated(["id","layout","policy"]).any()
    def step(x,action,gain):
        return advance(x,action,gain,system,12) if split=="fd" else spectral_step(x,action,gain,system)
    worst=0.
    for block in np.array_split(ids,8):
        orig,cmd,g = (np.stack(group) for group in tuple(zip(*[parameters(int(i),system,n,"fixed")[:3] for i in block])))
        history=cmd[:,:15].copy()
        if order=="shuffled":
            for i,row in zip(block,history):
                rng=np.random.default_rng([329781,int(i)])
                row[1:-1]=rng.permutation(row[1:-1])
        np.testing.assert_array_equal(np.sort(history,axis=1),np.sort(cmd[:,:15],axis=1))
        np.testing.assert_array_equal(history[:,[0,14]],cmd[:,[0,14]])
        x=orig
        for a in history.T:x=step(x,a,g[:,0])
        goal=np.zeros_like(x[...,::n//N])
        sign=np.array([np.random.default_rng([613,int(i)]).choice([-1.,1.]) for i in block])
        goal[:,0]=sign[:,None]*.55*forcing(grid(N))
        for _,sub in d[d.id.isin(block)].groupby(["layout","policy"]):
            sub=sub.set_index("id").loc[block]
            words=np.stack(sub.actions.map(json.loads))
            assert words.shape==(len(block),4) and (np.isin(words,ALPHABET).all() or sub.timeouts.sum()>0)
            actual=x.copy()
            accumulated=np.zeros(len(block))
            for action in np.repeat(words,4,axis=1).T:
                actual=step(actual,action,g[:,0])
                loss=np.mean((actual[...,::n//N]-goal)**2,axis=(1,2))
                accumulated+=.08*(loss+.012*action**2)
            worst=max(worst,np.abs(accumulated+loss-sub.J).max(),np.abs(.32*(words**2).sum(axis=1)-sub.energy).max())
    assert worst < 1e-10
    return dict(split=split,system=system,order=order,executions=len(d),max_error=worst,timeouts=int(d.timeouts.sum()))


if __name__=="__main__":
    jobs=[(s,p,o) for s in ("fd","spectral") for p in ("burgers","reaction") for o in ("alternating","shuffled")]
    with ProcessPoolExecutor(4) as pool:rows=list(pool.map(replay,jobs))
    (OUT/"aperiodic_audit.json").write_text(json.dumps(rows,indent=2)+"\n")
