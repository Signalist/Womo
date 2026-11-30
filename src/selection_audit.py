"""Check published Arrow fields, native scaling, matched clocks, sparse validation and recorded decisions."""
import json
import hashlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
import requests
import pyarrow as pa
import torch

from selection_data import ROOT,CONFIG,DATASET,SUB,BLOCK,read,clip_path,record_id,SCENES
from selection_forecasts import Operator,phases,OUT
from selection_rules import inputs,scores,check_lock,pick,risk_table


def source_check(scene):
    windows=read(CONFIG/f"{scene}_selection_windows.json")
    cases=[r for r in windows if r["phase"]=="test"]
    r=min(cases,key=lambda x:(x["file_size"],x["file"],x["start"]))
    cache=Path("cache/icml/selection-source")/scene
    cache.mkdir(exist_ok=True,parents=True)
    target=cache/Path(r["file"]).name
    if not target.exists():
        tmp=target.with_suffix(".part")
        with requests.get(DATASET+r["file"],params={"download":"true"},stream=True,timeout=(15,120)) as resp:
            resp.raise_for_status()
            with tmp.open("wb") as f:
                for b in resp.iter_content(1<<20):f.write(b)
        with tmp.open("rb") as f:assert hashlib.file_digest(f,"sha256").hexdigest()==r["shard_sha256"]
        tmp.replace(target)
    with target.open("rb") as f:assert hashlib.file_digest(f,"sha256").hexdigest()==r["shard_sha256"]
    matches=[x for x in windows if x["file"]==r["file"]]
    count=0
    with pa.memory_map(str(target)) as f:
        table=pa.ipc.open_stream(f).read_all()
        for x in matches:
            row=table["sim_id"].to_pylist().index(x["sim"])
            tt=np.frombuffer(table["t"][row].as_buffer(),"<f8")
            raw=np.load(clip_path(scene,x["sim"],x["start"]))
            for j,ch in enumerate(("u","v")):
                shape=[int(table[k][row].as_py()) for k in ("shape_t","shape_h","shape_w")]
                full=np.frombuffer(table[ch][row].as_buffer(),"<f4").reshape(shape)
                s=x["start"];e=s+len(raw)
                np.testing.assert_array_equal(full[s:e],raw[...,j]);count+=1
                assert tt[s]==x["time_start"] and tt[e-1]==x["time_end"]
    return dict(scene=scene,whole_shard_sha256=r["shard_sha256"],bytes=target.stat().st_size,
                original_channels_checked=count,example_sim=r["sim"])


def audit_scores(scene):
    windows=read(CONFIG/f"{scene}_selection_windows.json")
    df=pd.concat([pd.read_csv(inputs(scene,k)) for k in ("cal","test")],ignore_index=True)
    idx=[set((x["sim_id"],x["time_id"]) for x in read(ROOT/scene/"hf_dataset"/(f+"_index_real.json"))) for f in ("val","test")]
    for r in windows:
        assert (r["sim"],r["start"]) in idx[r["phase"]=="test"]
        assert r["shape"][0]==2*BLOCK[scene]
    assert np.isfinite(df[["sse","energy","pred_v2","true_v2"]].values).all()
    assert np.all(df.phase!=df.refresh) and np.all(df.audit!=df.refresh)
    checks=["sim","window","split","start","phase"]
    assert df.groupby(checks)[["true_v2","energy"]].nunique().eq(1).all().all()
    pers=df[df.model=="persistence"]
    assert pers.groupby(checks).sse.nunique().eq(1).all()
    # Exhaustive finite-population identity: mean across all 15 possible audit phases equals full loss per model.
    k=checks[:-1]+["model","branch"]
    all_cells=df.assign(loss=df.sse/df["count"]).groupby(k)
    expected=all_cells.loss.mean()
    full=all_cells.sse.sum()/all_cells["count"].sum()
    np.testing.assert_allclose(expected,full,rtol=1e-12,atol=1e-15)
    test=df[df.split=="test"];cal=df[df.split=="cal"]
    if scene=="foil":
        assert not set(test.re)&set(cal.re)
        assert not set(test.sim)&set(cal.sim)
        assert test.sim.nunique()==20 and cal.sim.nunique()==12
    else:
        # No shared Re in a training fold, and the later test windows exceed validation clocks on every repeated setting.
        for sim,g in test.groupby("sim"):
            assert g.start.min()>cal[cal.sim==sim].start.max()+2*BLOCK[scene]-1
        assert test.groupby(["re","window"])[["refresh","audit"]].nunique().eq(1).all().all()
    frozen=check_lock(scene)
    sparse=scores(cal,True)
    for key,decision in frozen.items():
        f=sparse if key=="global" else sparse[sparse.re!=int(key)]
        assert pick(risk_table(f))==decision
    return dict(phase_sse_rows=len(df),distinct_confirmatory_records=test.sim.nunique(),
                validation_records=cal.sim.nunique(),distinct_confirmatory_re=test.re.nunique(),
                max_unbiased_design_identity_error=float(np.max(abs(expected-full))))


@torch.inference_mode()
def native(scene):
    from types import SimpleNamespace
    import sys
    sys.path.insert(0,str((ROOT/"upstream").resolve()))
    from realpdebench.data.data_normalizer import GaussianNormalizer
    case=next(w for w in read(CONFIG/f"{scene}_selection_windows.json") if w["phase"]=="test")
    subset=pd.read_csv(inputs(scene,"test"))
    subset=subset[(subset.sim==case["sim"])&(subset.start==case["start"])]
    nt, stride = BLOCK[scene], SUB[scene]
    halfway = nt // 2
    uv = np.load(clip_path(scene,case["sim"],case["start"]))[:,::stride,::stride]
    prefix = torch.nn.functional.pad(torch.from_numpy(uv[:nt]),(0,1))
    normal = GaussianNormalizer(SimpleNamespace(dataset_dir=str(ROOT/scene)), device="cpu")
    h,w = prefix.shape[1:3]
    yy,xx = np.indices((h,w))
    phase = 4*(yy%4) + xx%4
    refresh, audit = phases(case)
    assert (subset.refresh==refresh).all() and (subset.audit==audit).all()
    errors = {key: 0. for key in ("B","S","O")}
    counts = {key: 0 for key in errors}
    def forward(op, fields):
        if scene=="controlled_cylinder":
            cond = torch.tensor(record_id(case["sim"]),dtype=fields.dtype).expand(nt,h,w,2)
            fields = torch.cat([fields,cond],dim=-1)
        x,_ = normal.preprocess(fields[None],torch.zeros((1,nt,h,w,3)))
        _,result = normal.postprocess(x,op.model(x))
        return result[0]
    truth = uv[nt+halfway:].astype(np.float64)
    for name,table in subset[subset.model!="persistence"].groupby("model"):
        op = Operator(scene,name,(nt,h,w))
        initial = forward(op,prefix)
        middle = initial[:halfway].clone()
        measured = torch.from_numpy(uv[nt:nt+halfway])
        mask = torch.from_numpy(phase==refresh)
        combined = torch.where(mask[None,:,:,None],measured,middle[...,:2])
        observed = torch.cat([combined,middle[...,2:]],dim=-1)
        branches = {"B":initial[halfway:], "S":forward(op,torch.cat([prefix[halfway:],middle]))[:halfway],
                    "O":forward(op,torch.cat([prefix[halfway:],observed]))[:halfway]}
        for row in table.itertuples():
            sites = phase==row.phase
            predicted = branches[row.branch][..., :2].numpy()[:,sites].astype(np.float64)
            rmse = np.sqrt(np.mean((predicted-truth[:,sites])**2))
            errors[row.branch] = max(errors[row.branch],abs(np.sqrt(row.sse/row.count)-rmse))
            counts[row.branch] += 1
    assert max(errors.values()) < 1e-6 and min(counts.values())>=3*15, (scene,errors,counts)
    return {"independently_recomputed_phase_errors":counts,"max_phase_rmse_difference":errors}


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser();p.add_argument("stage",choices=["source","scores"]);a=p.parse_args()
    if a.stage=="source":
        with ThreadPoolExecutor(2) as pool:result=list(pool.map(source_check,SCENES))
    else:
        torch.set_num_threads(2)
        result={s:{**audit_scores(s),**native(s)} for s in SCENES}
    (OUT/f"selection_{a.stage}_audit.json").write_text(json.dumps(result,indent=2)+"\n")
    print(result)
