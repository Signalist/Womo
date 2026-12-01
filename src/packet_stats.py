"""Lock pilot decisions, then reconstruct squared-error contrasts by physical group."""
import argparse
import hashlib
import json
import numpy as np
import pandas as pd

from packet_data import MODELS
from wake_stats import OUT


def files(scene):
    return [OUT/f"packet_{scene}_{suffix}.csv" for suffix in ("bank_inputs","bank","pilot_inputs","pilot")]


def digests(scene):
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files(scene)}


def verify_lock(scene):
    p=json.loads((OUT/f"packet_{scene}_lock.json").read_text())
    assert p["files"]==digests(scene)
    return p["choices"]


def pool(d):
    return d.groupby(["group","sim"]).mean(numeric_only=True).groupby("group").mean().mean()


def lock(scene):
    df=pd.read_csv(OUT/f"packet_{scene}_pilot.csv")
    choices={}
    for m,part in df.groupby("model"):
        g = pool(part)
        lam = float(np.clip(g.a/g.v,0,1)) if g.v>0 else 0.
        g["F"] = g.K-2*lam*g.a+lam**2*g.v
        free = min(("B","S","C","K"),key=lambda n:g[n])
        paid = min(("O","F"),key=lambda n:g[n])
        unit = g[free]
        choices[m] = dict(scale=lam,free=free,paid=paid,free_pilot_risk=unit,
                          at_zero=paid if g[paid]<unit else free,at_one=paid if g[paid]+.01*unit<unit else free)
    payload = json.dumps(dict(files=digests(scene),choices=choices),sort_keys=True,indent=2)+"\n"
    out=OUT/f"packet_{scene}_lock.json"
    if out.exists() and out.read_text()!=payload: raise ValueError("Pilot decisions changed")
    out.write_text(payload)


def resample(d,scene,rng):
    if scene=="convection":
        strata=[g.to_numpy() for _,g in d.groupby(level="group")]
        return sum(x[rng.integers(len(x),size=(60000,len(x)))].mean(1)/len(strata) for x in strata)
    g=d.groupby("group").mean().to_numpy()
    return g[rng.integers(len(g),size=(60000,len(g)))].mean(1)


def stats():
    rows=[]; details=[]; paired=[]
    rng=np.random.default_rng(74055)
    for scene,models in MODELS.items():
        d=pd.read_csv(OUT/f"packet_{scene}_test.csv")
        swap=pd.read_csv(OUT/f"packet_{scene}_swap.csv")
        lock=verify_lock(scene)
        for m in (*models,"persistence"):
            q=lock[m];g=d[d.model==m].copy()
            lam=q["scale"]
            g["F"]=g.K-2*lam*g.a+lam**2*g.v
            g["selected_free"]=g[q["free"]]
            g["selected_paid"]=g[q["paid"]]
            g["at_zero"]=g[q["at_zero"]]
            g["at_one"]=g[q["at_one"]]+(.01*q["free_pilot_risk"] if q["at_one"] in ("F","O") else 0.)
            keys=["group","sim"]
            scores=g.groupby(keys)[["B","S","C","K","O","F","selected_free","selected_paid","at_zero","at_one"]].mean()
            joined=scores.join(swap[swap.model==m].set_index(keys)[["own","swapped","centred","cross","variance"]],validate="one_to_one")
            np.testing.assert_allclose(joined.O,joined.own,rtol=1e-11,atol=1e-15)
            np.testing.assert_allclose(joined.swapped-joined.O,joined.cross,rtol=1e-8,atol=1e-14)
            np.testing.assert_allclose(joined.centred-joined.O,joined.cross/2-joined.variance,rtol=1e-8,atol=1e-14)
            joined["specificity"]=joined.swapped-joined.O
            joined["fresh_vs_bank"]=joined.K-joined.O
            joined["fresh_vs_stale"]=joined.C-joined.O
            joined["fresh_vs_self"]=joined.S-joined.O
            joined["centred_gain"]=joined.centred-joined.O
            joined["free_minus_paid"]=joined.selected_free-joined.selected_paid
            joined["scaled_gain"]=joined.O-joined.F
            joined["paid_policy_gain"]=joined.selected_free-joined.at_one
            cols=["O","specificity","fresh_vs_bank","fresh_vs_stale","fresh_vs_self","centred_gain",
                  "free_minus_paid","scaled_gain","paid_policy_gain"]
            values=joined.groupby("group").mean().mean()
            samples=resample(joined[cols],scene,rng)
            for j,metric in enumerate(cols[1:],1):
                alpha=.025/6 if metric in ("specificity","fresh_vs_bank") and m==models[0] else .025
                ratios=samples[:,j]/samples[:,0]
                lo,hi=np.quantile(ratios,[alpha,1-alpha])
                rows.append(dict(scene=scene,model=m,metric=metric,raw=values[metric],relative=values[metric]/values.O,
                                 lower=lo,upper=hi,family=6 if alpha<.025 else 1,n_groups=len(joined.groupby("group")),n_records=len(joined)))
            setup = dict(q)
            setup["choice_at_zero"] = setup.pop("at_zero")
            setup["choice_at_one"] = setup.pop("at_one")
            details.append(dict(scene=scene,model=m,**setup,**values[scores.columns].to_dict()))
            paired.append(joined.reset_index().assign(scene=scene,model=m))
    pd.concat(paired,ignore_index=True).to_csv(OUT/"packet_by_record.csv",index=False)
    pd.DataFrame(details).to_csv(OUT/"packet_risks.csv",index=False)
    stats=pd.DataFrame(rows)
    stats.to_csv(OUT/"packet_contrasts.csv",index=False)
    print(stats[stats.family==6].to_string(index=False))


if __name__=="__main__":
    arg=argparse.ArgumentParser()
    arg.add_argument("stage",choices=("lock","stats"));arg.add_argument("scene",choices=MODELS,nargs="?")
    a=arg.parse_args()
    if a.stage=="lock": lock(a.scene)
    else: stats()
