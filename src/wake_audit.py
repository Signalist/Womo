"""Verify a complete Arrow stream and reproduce blind scores using the upstream normalizer."""
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from types import SimpleNamespace
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import requests
import torch
from wake_eval import Forecast, SHAPE, lattice, OUT
from wake_fetch import CONFIG, ROOT, DATASET, clip_path, check_clip


def shard(case):
    import pyarrow as pa
    folder=Path("cache/icml/source-check")
    folder.mkdir(parents=True,exist_ok=True)
    path=folder/Path(case["file"]).name
    if not path.exists():
        tmp=path.with_suffix(".part")
        with requests.get(DATASET+case["file"],params={"download":"true"},stream=True,timeout=(20,120)) as response:
            response.raise_for_status()
            with tmp.open("wb") as f:
                for block in response.iter_content(1<<20):
                    f.write(block)
        with tmp.open("rb") as f:
            assert hashlib.file_digest(f,"sha256").hexdigest()==case["lfs_sha256"]
        tmp.replace(path)
    with path.open("rb") as f:
        assert hashlib.file_digest(f,"sha256").hexdigest()==case["lfs_sha256"]
    with pa.memory_map(str(path)) as file:
        batch=pa.ipc.open_stream(file).read_all()
        row=batch["sim_id"].to_pylist().index(str(case["re"])+".h5")
        t=np.frombuffer(batch["t"][row].as_buffer(),"<f8")
        assert np.allclose(np.diff(t),.005)
        for j,ch in enumerate(("u","v")):
            arr=np.frombuffer(batch[ch][row].as_buffer(),"<f4").reshape(case["shape"])
            for w in case["clips"]:
                i=w["start"]
                np.testing.assert_array_equal(np.load(clip_path(case,i))[...,j],arr[i:i+40])
                assert t[i]==w["first_time"] and t[i+39]==w["final_time"]
    return dict(full_shard_re=case["re"],full_shard_bytes=path.stat().st_size,sha256=case["lfs_sha256"])


@torch.inference_mode()
def scores(case):
    torch.set_num_threads(2)
    from scipy.linalg import svdvals
    sys.path.insert(0,str((ROOT/"upstream").resolve()))
    from realpdebench.data.data_normalizer import GaussianNormalizer
    norm=GaussianNormalizer(SimpleNamespace(dataset_dir=str(ROOT)),device="cpu")
    rows=[]
    for m in ("numerical","finetune","dmd"):
        model=Forecast(m)
        for wi,w in enumerate(case["clips"]):
            assert check_clip(clip_path(case,w["start"]),w)
            uv=torch.from_numpy(np.load(clip_path(case,w["start"])))
            prefix=torch.nn.functional.pad(uv[:20],(0,1))[None]
            x,_=norm.preprocess(prefix,prefix)
            value=model.model(x)
            _,physical=norm.postprocess(x,value)
            renormalized,_=norm.preprocess(physical,prefix)
            _,official=norm.postprocess(x,renormalized)
            mask=torch.from_numpy(lattice(wi))
            target=uv[-10:][:,~mask].double()
            def error(target_grid):
                e=target_grid[0,-10:,...,:2][:,~mask].double()-target
                return float(e.square().mean().sqrt())
            single=error(physical)
            item=dict(re=case["re"],start=w["start"],model=m,native_rmse=single,
                      author_eval_rmse=error(official))
            if m=="dmd":
                def cond(field):
                    a=field[0,:19,...,:2].reshape(19,-1).numpy()
                    s=svdvals(a)
                    return float(s[0]/s[-1])
                pred_input=torch.cat((x[:,-10:,...,:2],renormalized[:,:10]),dim=1)
                item.update(prefix_condition=cond(x),self_condition=cond(pred_input))
            rows.append(item)
    return rows


if __name__=="__main__":
    cases=json.loads((CONFIG/"wake_windows.json").read_text())
    split=json.loads((ROOT/"indices/test_index_real.json").read_text())
    official={(x["sim_id"],x["time_id"]) for x in split}
    for c in cases:
        sim=f"{c['re']}.h5"
        assert sim in json.loads((ROOT/"indices"/f"{c['stratum']}_test_params_real.json").read_text())
        assert all((sim,w["start"]) in official for w in c["clips"])
    full=shard(next(c for c in cases if c["re"]==9656))
    with ProcessPoolExecutor(4) as pool:
        frame=pd.DataFrame(row for group in pool.map(scores,cases) for row in group)
    saved=pd.read_csv(OUT/"wake_windows.csv.gz").query("policy=='blind' and model!='persistence'")
    joined=frame.merge(saved,on=["re","start","model"],validate="one_to_one")
    assert len(joined)==180
    target=np.sqrt((joined.sse_u+joined.sse_v)/joined["count"])
    np.testing.assert_allclose(joined.native_rmse,target,atol=1e-8,rtol=1e-6)
    frame.to_csv(OUT/"wake_upstream_scores.csv",index=False)
    d=frame[frame.model=="dmd"]
    delta=frame.author_eval_rmse-frame.native_rmse
    full.update(blind_scores=len(frame),max_abs_rmse_recompute=float(np.max(abs(joined.native_rmse-target))),
                author_scaling_max_abs_rmse=float(np.max(abs(delta))),dmd_median_prefix_condition=float(d.prefix_condition.median()),
                dmd_median_self_condition=float(d.self_condition.median()))
    (OUT/"wake_audit.json").write_text(json.dumps(full,indent=2)+"\n")
    print(full)
