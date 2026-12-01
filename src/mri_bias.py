"""Post hoc deterministic biased comparator on the full-rank MRI forecast pairs."""
import numpy as np
import pandas as pd

from channel_spectrum import finite_atoms, rank_three_biased, rank_three_exact
from mri_planes import OUT, plane_windows


def main():
    rows=[]
    optimal=[]
    for build in ("m_c2","m_r"):
        for plane,t,_,v,_ in plane_windows(build):
            future=v[4:]
            delta=np.broadcast_to(v[3]-v[2],future.shape).reshape(-1,3)
            residual=(future-v[3]-.5*(v[3]-v[2])).reshape(-1,3)
            u,s,vh=np.linalg.svd(delta,full_matrices=False)
            q=vh[0]
            exact=2*np.mean(residual*delta)
            estimate=(2/delta.size)*((residual@q)@(delta@q))
            bias_bound=s[1:]@s[1:]
            np.testing.assert_allclose(np.linalg.norm(delta-np.outer(delta@q,q))**2,bias_bound,rtol=1e-10)
            risk,law,active,corrected=rank_three_biased(s)
            prob,atoms=finite_atoms(*law)
            estimates=(2/delta.size)*np.einsum("nij,ij->n",atoms,u.T@residual@vh.T)
            errors=estimates-exact
            optimal.append(dict(build=build,plane=plane,start=t,risk=risk,active=active,
                corrected=corrected,mse=prob@(errors**2),bias=prob@errors,
                regret=abs(exact)*(prob@((estimates>0)!=(exact>0)))))
            rows.append(dict(build=build,plane=plane,start=t,exact_gap=exact,estimate=estimate,
                         score_error=estimate-exact,regret=abs(exact)*((estimate>0)!=(exact>0)),
                         deterministic=bias_bound,unbiased=rank_three_exact(s)))
    biased=pd.DataFrame(optimal)
    biased.to_csv(OUT/"mri_biased_optimal.csv",index=False)
    for k,g in biased.groupby("build"):
        print(k,"randomized biased RMSE",np.sqrt(g.mse.mean()),"regret",g.regret.mean())
    df=pd.DataFrame(rows)
    df.to_csv(OUT/"mri_bias.csv",index=False)
    for k,g in df.groupby("build"):
        print(k,"deterministic bound smaller",int((g.deterministic<g.unbiased).sum()),"/",len(g),
              "score RMSE",np.sqrt(np.mean(g.score_error**2)),"winner regret",g.regret.mean())


if __name__=="__main__":
    main()
