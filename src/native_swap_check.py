"""Independent small-game and full-field checks for the swap audit."""
from functools import lru_cache
from itertools import combinations
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from native_swap_audit import CONFIG, RESULT, ERR_TOL, velocity

OUT = Path("results/icml/native_swap_check.json")


def game(size, budget):
    masks = np.arange(1,2**size)
    labels = (masks[:,None] >> np.arange(size)) & 1
    zero = np.zeros(len(masks),dtype=np.int8)

    @lru_cache(None)
    def trees(remaining, depth):
        if depth==0:
            return [zero]
        rows = {}
        for i in remaining:
            children=trees(tuple(j for j in remaining if j!=i),depth-1)
            bit = labels[:,i].astype(np.int8)
            for left in children:
                for right in children:
                    yields=np.where(bit,bit+right,left)
                    rows[yields.tobytes()]=yields
        return list(rows.values())

    pay=np.stack(trees(tuple(range(size)),budget)).T.astype(float)
    direct=labels[:,:budget].sum(axis=1)
    # Optimize over mixtures of all deterministic adaptive decision trees.
    objective=np.r_[np.zeros(pay.shape[1]),-1]
    differences=[]
    for radius in {1,budget}:
        best=np.minimum.reduce([np.full(len(labels),budget),direct+radius,labels.sum(axis=1)])
        matrix=np.vstack([np.column_stack([-pay,best]),np.column_stack([-pay,np.zeros(len(best))])])
        for keep in (0.,budget/size,.8,.95,1.):
            rhs=np.r_[np.zeros(len(best)),-keep*direct]
            sol=linprog(objective,A_ub=matrix,b_ub=rhs,A_eq=[np.r_[np.ones(pay.shape[1]),0]],
                        b_eq=[1],bounds=(0,1),method="highs")
            assert sol.success
            predicted=min(budget/size,(1-keep)*budget/(size-budget))
            differences.append(abs(-sol.fun-predicted))
    return max(differences)


def check_oracle():
    count = 0
    for n in range(2,9):
        for b in range(1,n):
            choices=[set(c) for c in combinations(range(n),b)]
            proposal=choices[0]
            for mask in range(1<<n):
                hits={i for i in range(n) if mask>>i&1}
                kin=len(hits & proposal)
                for d in range(b+1):
                    available=[len(hits&q) for q in choices if len(q-proposal)<=d]
                    assert max(available)==min(b,kin+d,len(hits))
                    count+=1
    return count


def field_labels(rows, domain):
    score,errors=[],[]
    for row in (r for r in rows if r["dataset"]==domain):
        x=velocity(row).astype(float)
        for start in range(0,256,8):
            for col in range(0,512,8):
                prev,mid,last=x[:,start:start+8,col:col+8]
                forecasts=np.stack([mid,mid+(mid-prev)/2,2*mid-prev])
                sq=np.mean((forecasts-last)**2,axis=-1)
                probes=sq[:,[1,1,5,5],[1,5,1,5]]
                winner=probes.mean(axis=1).argmin()
                diffs=probes-probes[winner]
                signed=diffs.mean(axis=1)/(diffs.std(axis=1,ddof=1)*.5+1e-12)
                signed[winner]=np.inf
                score.append(signed.min())
                errors.append(sq[winner].mean()-sq.mean(axis=(1,2)).min()>ERR_TOL)
    return np.array(score),np.array(errors)


def check_fields():
    rows=json.loads((CONFIG/"native_swap_fields.json").read_text())
    main=json.loads(RESULT.read_text())
    verified={}
    for domain,seed in (("shear_flow",571105),("planetswe",571106)):
        score,e = field_labels(rows, domain)
        order=np.argsort(score,kind="stable")
        b=len(order)//4
        s=int(np.ceil(.08*b))
        rng=np.random.default_rng(seed)
        groups=[order[:b],order[b:]]
        paid=[rng.choice(g,k,replace=False) for g,k in zip(groups,(b-s,s))]
        counts=[int(e[g].sum()) for g in groups]
        seen=[int(e[g].sum()) for g in paid]
        assert counts==main[domain]["group_totals"] and seen==main[domain]["purchased_hits"]
        verified[domain]=dict(full_group_counts=counts,paid_counts=seen)
    return verified


def main():
    cases=[(n,b) for n in (3,4,5) for b in range(1,min(n,3))]
    cases.append((4,3))
    error=max(game(n,b) for n,b in cases)
    assert error<1e-8
    out=dict(adaptive_game_comparisons=5*sum(len({1,b}) for _,b in cases),maximum_game_difference=error,
             comparator_enumerations=check_oracle(),independent_field_replay=check_fields())
    OUT.write_text(json.dumps(out,indent=2)+"\n")


if __name__=="__main__":
    main()
