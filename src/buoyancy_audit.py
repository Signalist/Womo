"""Repeat the blind rollout with the publisher's formatter, normalization and physical-unit history."""
import json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
import torch
import yaml
from buoyancy_eval import load_model, ROOT, RA, OUT


@torch.inference_mode()
def evaluate(job):
    ra,name=job
    torch.set_num_threads(2)
    model=load_model(name)
    from the_well.data.data_formatter import DefaultChannelsFirstFormatter
    from the_well.data.normalization import ZScoreNormalization
    formatter=DefaultChannelsFirstFormatter(None)
    norm=ZScoreNormalization(yaml.safe_load((ROOT/"stats.yaml").read_text()),["buoyancy","pressure","velocity"],[])
    with np.load(ROOT/"clips"/f"Ra1e{ra}.npz") as z:
        a=torch.from_numpy(z["fields"])
    rows=[]
    for i,native in enumerate(a):
        batch={"input_fields":norm.normalize_flattened(native[None,:4],"variable"),
               "output_fields":native[None,4:]}
        results=[]
        for k in range(8):
            (x,),_=formatter.process_input(batch)
            out=formatter.process_output_channel_last(model(x))
            field=norm.denormalize_flattened(out,"variable")
            results.append(field[0])
            history=norm.denormalize_flattened(batch["input_fields"],"variable")
            history=torch.cat([history[:,1:],formatter.process_output_expand_time(field)],dim=1)
            batch["input_fields"]=norm.normalize_flattened(history,"variable")
        pred=torch.stack(results[4:])[...,2:]
        mask=np.ones(pred.shape[1:3],dtype=bool)
        mask[i%4::4,(2*i+1)%4::4]=False
        e=(pred-native[8:,...,2:])[:,mask].double()
        rows.append(dict(log_ra=ra,model=name,trajectory=i,upstream_rmse=float(e.square().mean().sqrt())))
    return rows


if __name__=="__main__":
    with ProcessPoolExecutor(3) as pool:
        scores=pd.DataFrame(r for group in pool.map(evaluate,[(ra,m) for ra in RA for m in ("FNO","UNetClassic")]) for r in group)
    data=pd.read_csv(OUT/"buoyancy_trajectories.csv").query("policy=='blind' and model!='persistence'")
    matched=scores.merge(data,on=["log_ra","model","trajectory"],validate="one_to_one")
    original=np.sqrt((matched.sse_u+matched.sse_v)/matched["count"])
    assert len(scores)==40
    np.testing.assert_allclose(original,matched.upstream_rmse,rtol=2e-5,atol=1e-7)
    audit=dict(trajectories_times_models=len(scores),max_native_rmse_difference=float(np.max(abs(original-matched.upstream_rmse))))
    (OUT/"buoyancy_audit.json").write_text(json.dumps(audit,indent=2)+"\n")
    print(audit)
