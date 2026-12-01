"""Effect of three noise-optimal sketches on issued spectra and reconstructed test vectors."""
from pathlib import Path
import json

import numpy as np
import pandas as pd

from acoustic_audit import forecast,partition,windows
from channel_spectrum import spectrum_bounds


OUT=Path("results/icml")


def raw():
    fit=json.loads((OUT/"acoustic_fit.json").read_text())
    block,starts=partition("test")
    batch=windows(block,starts,11)
    d,_,_,time=forecast(batch,fit)
    _,last,beams,_=batch
    from acoustic_audit import W
    residual=beams@W.T-last[:,None]-.5*d
    rows=[]
    for mat,r,start in zip(d,residual,time):
        u,s,vh=np.linalg.svd(mat,full_matrices=False)
        j=u.T@r@vh.T
        total=s.sum()
        matrix=np.diag(total*s)-np.outer(s,s)
        spectral=np.diag(j)@matrix@np.diag(j)
        sign=sum(s[a]*s[b]*(j[a,b]+j[b,a])**2 for a in range(len(s)) for b in range(a+1,len(s)))
        lift=sign+.5*s[0]*s[1]*((j[0,0]-j[1,1])**2-(j[0,1]+j[1,0])**2)
        low,high=spectrum_bounds(s)
        worst=np.linalg.eigvalsh(matrix)[-1]
        for name,var,bound in (("spectral",spectral,worst),("balanced_sign",sign,2*s[0]*s[1]),("lifted",lift,high)):
            rows.append(dict(start=start,design=name,mse=var*(2/mat.size)**2,coefficient=bound,
                             unavoidable_lower=low,white_noise=total**2))
    pd.DataFrame(rows).to_csv(OUT/"acoustic_configurable.csv",index=False)


def stats():
    data=pd.read_csv(OUT/"acoustic_configurable.csv")
    by=data.pivot(index="start",columns="design",values="coefficient")
    results=[]
    for k,d in data.groupby("design"):
        ratio=by.lifted/by[k]
        results.append(dict(design=k,rmse=np.sqrt(d.mse.mean()),
            median_lifted_coefficient_ratio=ratio.median(),min_ratio=ratio.min(),max_ratio=ratio.max(),
            strict_improvements=int((ratio<1.-1e-12).sum()),n=len(d)))
    out=pd.DataFrame(results)
    out.to_csv(OUT/"acoustic_configurable_summary.csv",index=False)
    print(out.to_string(index=False))


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=("raw","stats"))
    if p.parse_args().stage=="raw": raw()
    else: stats()
