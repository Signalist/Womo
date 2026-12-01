"""Replay physical scalar measurements and check the trace/traceless bounds from source."""
import json

import numpy as np
import pandas as pd

from bias_transfer import FIT, OUT, source


def main():
    fits=json.loads(FIT.read_text())
    records=pd.read_csv(OUT/"bias_windows.csv.gz").set_index(["subject","start"])
    maximum=0.
    count=0
    with source() as archive:
        for subject in range(1,11):
            with archive.open(f"MHEALTHDATASET/mHealth_subject{subject}.log") as f:
                data=np.loadtxt(f,usecols=[0,1,2])/9.80665
            prefix=data[:len(data)//64*64].reshape(-1,64,3)
            finite=np.isfinite(prefix[:,:32]).all((1,2)) & np.isfinite(prefix[:,[35,47]]).all((1,2))
            starts=np.flatnonzero(finite)*64
            prefix=prefix[finite]
            last=prefix[:,31]
            features=np.concatenate([(prefix[:,i]-last) for i in range(16,32)]+[last],axis=1)
            delta=((features-fits["mean"])/fits["scale"]@fits["coefficient"]+fits["intercept"]).reshape(-1,2,3)
            midpoint=last[:,None]+.5*delta
            r=prefix[:,[35,47]]-midpoint
            gap=((prefix[:,[35,47]]-last[:,None])**2-(r-.5*delta)**2).mean((1,2))
            u,s,vh=np.linalg.svd(delta,full_matrices=False)
            p,q=s.T
            norm=np.hypot(p,q)
            d=2*p*q/(p+q+norm)
            mean=s-d[:,None]*s[:,::-1]/norm[:,None]
            # Intersect the mass line with the second-coordinate-zero boundary.
            h=np.column_stack((p,-q))/norm[:,None]
            upper=mean[:,1]/(-h[:,1])
            lower=-d**2/upper
            prob_low=upper/(upper-lower)
            mse=np.zeros(len(s));bias=mse.copy();wrong=mse.copy()
            for z,prob in ((upper,1-prob_low),(lower,prob_low)):
                masses=mean+z[:,None]*h
                if z is upper:
                    masses[:,1]=0
                for sign in (-1,1):
                    b=np.sqrt(np.maximum(masses,0))*[1,sign]
                    length=np.linalg.norm(b,axis=1)
                    axis=np.einsum("ni,nij->nj",b,vh)/length[:,None]
                    weight=np.einsum("nij,nj->ni",u,b)*length[:,None]
                    acquired=np.einsum("ntj,nj->nt",r,axis)
                    score=np.sum(weight*acquired,axis=1)/3
                    mse+=.5*prob*(score-gap)**2
                    bias+=.5*prob*(score-gap)
                    wrong+=.5*prob*((score>0)!=(gap>0))
            j=u.transpose(0,2,1)@r@vh.transpose(0,2,1)
            sym=(j+j.transpose(0,2,1))/2
            norm2=(sym**2).sum((1,2))
            trace=j.trace(axis1=1,axis2=2)
            predicted=d**2*norm2/9
            unbiased=p*q*(norm2-.5*trace**2)/9
            ref=records.loc[subject].loc[starts]
            pairs=[(gap,ref.gap),(mse,ref.biased_mse),(predicted,ref.biased_mse),
                   (bias,ref.biased_bias),(wrong,ref.biased_wrong),(unbiased,ref.unbiased_mse)]
            for x,y in pairs:
                np.testing.assert_allclose(x,y,atol=3e-11,rtol=2e-10)
                maximum=max(maximum,float(np.max(abs(x-y))))
            count+=len(ref)
    if count!=len(records):
        raise ValueError("Window coverage differs")
    report=dict(windows=count,quantities_per_window=6,maximum_absolute_difference=maximum,
                checks=["dense reference loss","physical biased MSE","symmetric projector MSE",
                        "physical signed bias","physical wrong-winner probability","traceless projector MSE"])
    (OUT/"bias_replay.json").write_text(json.dumps(report,indent=2)+"\n")
    print(report)


if __name__=="__main__":
    main()
