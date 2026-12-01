"""Certificate checks for the three-component biased verifier."""
import numpy as np
import pandas as pd
from bias_validation import actual,unrestricted
from channel_spectrum import rank_three_biased
from spectrum_audit import OUT


def audit(s):
    opt,law,active,fix=rank_three_biased(s)
    p,x=law
    if p.min()<0 or x.min() < -2e-12:
        raise ValueError((s,p,x))
    np.testing.assert_allclose(p.sum(),1.,atol=1e-10)
    realized=np.linalg.eigvalsh(actual(s,law))[-1]
    np.testing.assert_allclose(realized,opt,rtol=0,atol=3e-9)
    return dict(s2=s[1],s3=s[2],optimum=opt,realized=realized,active=active,corrected=fix)


def main():
    rows=[]
    rng=np.random.default_rng(81357)
    spectra=[(i/10,j/10) for i in range(1,11) for j in range(1,i+1)]
    spectra.extend(np.sort(rng.uniform(.015,1,(75,2)),axis=1)[:,::-1])
    for q,r in spectra:
        s=np.array([1.,q,r])
        row=audit(s)
        value,status=unrestricted(s)
        row.update(numerical=value,status=status)
        np.testing.assert_allclose(value,row["optimum"],rtol=0,atol=3e-6)
        rows.append(row)
    df=pd.DataFrame(rows)
    df.to_csv(OUT/"biased_three_validation.csv",index=False)
    rng=np.random.default_rng(81358)
    stress=pd.DataFrame([audit(np.r_[1.,np.sort(10**rng.uniform(-3,0,2))[::-1]]) for _ in range(3000)])
    stress.to_csv(OUT/"biased_three_stress.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    print("Unrestricted gap",abs(df.numerical-df.optimum).max(),"stress gap",
          abs(stress.realized-stress.optimum).max(),"active sizes",df.active.value_counts().to_dict(),
          "leaf corrections",int(df.corrected.sum()))


if __name__=="__main__":
    main()
