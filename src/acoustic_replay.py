"""Audit the acoustic example independently of the primary decoder, using source beams."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat

OUT = Path("results/icml")


def verify():
    meta=json.loads(Path("configs/icml/acoustic_source.json").read_text())
    file=Path("data/packet_value/acoustic/Example_Beam_data_sync.mat")
    assert hashlib.sha256(file.read_bytes()).hexdigest()==meta["sha256"]
    raw=loadmat(file,variable_names=["vel_beam"])["vel_beam"].astype(float)
    # Reconstruct the publisher's azimuth/polar convention independently.
    offsets=np.array([[4.411,-.948,0.],[4.421,.012,0.],[4.421,.972,0.],[4.421,.012,.740]])
    az=np.arctan2(offsets[:,1],offsets[:,0])
    polar=np.arccos(offsets[:,2]/np.linalg.norm(offsets,axis=1))
    q=np.column_stack((np.sin(polar)*np.cos(az),np.sin(polar)*np.sin(az),np.cos(polar)))
    transform=np.linalg.solve(q.T@q,q.T)
    leads=[1,2,4,8,12,16,20,24]
    stop1,stop2=int(.4*len(raw)),int(.6*len(raw))
    coverage=[]
    def window_rows(first,last,cell):
        rows=[]
        for t in range(first,last-31,32):
            beam=raw[t:t+32,:,cell-1]
            hist=beam[:8]
            future=beam[np.array(leads)+7]
            if not np.isfinite(hist).all() or not np.isfinite(future).all(): continue
            vec=hist@transform.T
            x=np.r_[(vec-vec[-1]).ravel(),vec[-1]]
            rows.append((t,x,vec[-1],future))
        coverage.append(dict(first=first,last_exclusive=last,cell=cell,candidates=(last-first)//32,valid=len(rows)))
        return rows

    train=window_rows(0,stop1,11)
    x=np.stack([v[1] for v in train])
    y=np.stack([(b@transform.T-z).ravel() for _,_,z,b in train])
    avg=x.mean(0);sd=x.std(0);sd[sd<1e-12]=1
    intercept=y.mean(0)
    z=(x-avg)/sd
    stacked=np.vstack((z,np.eye(x.shape[1])*np.sqrt(.001*len(x))))
    rhs=np.vstack((y-intercept,np.zeros((x.shape[1],y.shape[1]))))
    coef=np.linalg.lstsq(stacked,rhs,rcond=None)[0]
    def issued(feature):
        return (((feature-avg)/sd)@coef+intercept).reshape(len(leads),3)
    pilot=window_rows(stop1,stop2,11)
    moment=np.stack([b-(last+.5*issued(x))@q.T for t,x,last,b in pilot])
    power=np.einsum("wtj,wuj->jtu",moment,moment)/len(pilot)
    records=[]
    maximum=0.
    published=pd.read_csv(OUT/"acoustic_windows.csv.gz").set_index(["cell","start","design"])
    for cell in range(1,21):
        for t,x,last,beams in window_rows(stop2,len(raw),cell):
            D=issued(x);F=np.broadcast_to(last,D.shape);G=F+D
            y=beams@transform.T
            gap=np.mean((y-F)**2)-np.mean((y-G)**2)
            d=D@transform; r=beams-((F+G)/2)@q.T
            individual=2*(d*r)/D.size
            energy=np.sum(d*d,axis=0); rms=np.sqrt(energy); index=energy.argmax()
            raw_min=energy/energy.sum()
            if energy[index]>energy.sum()-energy[index]:
                tail=np.sqrt(energy.sum()-energy[index])
                new_value=rms[index]/(rms[index]+tail)
                raw_min*= (1-new_value)/(1-raw_min[index]);raw_min[index]=new_value
            pil=np.sqrt(np.einsum("ti,itu,ui->i",d,power,d))
            estimates={}
            for name,p in [("uniform",np.full(4,.25)),("native_minimax",raw_min),("pilot",pil/pil.sum()),("native_norm",rms/rms.sum())]:
                # The total variance of a single categorical draw has a closed form.
                e=individual.sum(0)
                estimates[name]=np.sum(e**2/p)-gap**2
            # Two independent four-lead draw groups; variance adds.
            per_lead=individual.sum(1).reshape(2,4)
            estimates["sparse_times"]=16*per_lead.var(axis=1).sum()
            for name,val in estimates.items():
                ref=published.loc[(cell,t,name)]
                maximum=max(maximum,abs(ref.mse-val))
                np.testing.assert_allclose([val,gap],[ref.mse,ref.gap],rtol=1e-8,atol=5e-11)
                records.append((cell,t,name))
    assert len(records)==len(published) and len(set(records))==len(records)
    cov=pd.DataFrame(coverage)
    cov.to_csv(OUT/"acoustic_coverage.csv",index=False)
    report=dict(raw_cells=len(cov[cov["first"]==stop2]),scored_comparisons=len(records),max_absolute_mse_difference=maximum,
                reconstruction="Publisher azimuth/polar geometry, normal equations for beam reconstruction, augmented least squares for ridge; closed-form conditional variances.")
    (OUT/"acoustic_verification.json").write_text(json.dumps(report,indent=2)+"\n")
    print(report)


if __name__=="__main__":
    verify()
