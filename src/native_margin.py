"""Allocate the same byte by its effect on all later additive-cost queries."""
import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import csv
import gzip
from hashlib import sha256
from itertools import combinations, product
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from joint_decode_data import read_weather
from native_delayed import calibration, model_pair
from native_exchange_physical import REDUCED
from native_report import AUDIT, OUT, REPORT, choose, query_costs, query_from_gaps, report_geometry, score_coefficients
from native_report_physical import LOCK as PHYSICAL, prepare
from native_triplet import BASIS, FIT, MASKS, OLD, restricted
from ndbc_deployment import COLUMNS, ROOT, fetch
from twin_native_noise import ARCHIVE, FIT as TWIN, development, digest, members, series

LOCK = Path("configs/icml/native_margin.json")
METHODS = ("margin", "squared", "fixed4", "single8")
SPLITS = ((0,8), (2,6), (3,5), (4,4), (5,3), (6,2), (8,0))
PAIRS = np.stack([BASIS[i]-BASIS[j] for i,j in combinations(range(3),2)])


def allocate(remainder):
    _, _, right = np.linalg.svd(remainder,full_matrices=False)
    rotations = np.stack([np.broadcast_to(np.eye(2),right.shape),right.swapaxes(-1,-2)],axis=2)
    scale = np.linalg.norm(remainder[:,:,None] @ rotations,axis=-2)
    raw = 3*np.maximum(scale,2.**-20)
    bits = np.asarray(SPLITS)
    max_level = ((1 << bits)-1)//2
    inv_step = np.maximum(1,max_level)
    step = raw[:,:,:,None]/inv_step
    half = step*np.where(bits==0,1.,.5)
    pairs = np.einsum("pi,nsfij->nsfpj",PAIRS,rotations)
    bound = np.einsum("nsfpi,nsfki->nsfkp",np.abs(pairs),half).max(axis=-1)
    squared = (half**2).sum(axis=-1)
    shape = bound.shape[:2]
    choices = np.stack([bound.reshape(*shape,-1).argmin(axis=-1),
                        squared.reshape(*shape,-1).argmin(axis=-1),
                        np.full(shape,SPLITS.index((4,4))),
                        np.full(shape,len(SPLITS)+SPLITS.index((8,0)))])
    return rotations,raw,bound,choices


def layout(rotation,half_width,bits):
    max_level = ((1 << bits)-1)//2
    multiplier = np.maximum(max_level,1)
    step=half_width/multiplier
    return rotation, max_level, step


def thresholds(rotations,width,bound,choice):
    basis,split = np.divmod(choice,len(SPLITS))
    i,j = np.indices(choice.shape)
    bits = np.asarray(SPLITS)[split]
    matrix,limit,step = layout(rotations[i,j,basis],width[i,j,basis],bits)
    return matrix,bits,limit,step,bound[i,j,basis,split]


def binary_packet(audit,index,residual,matrix,bits,limits,step):
    value=np.einsum("nsi,nsij->nsj",residual,matrix)
    scaled=np.divide(value,step,out=np.zeros_like(value),where=step>0.)
    rounded=np.rint(scaled)
    code=np.clip(rounded,-limits,limits).astype(np.int16)
    stored=code+limits
    byte=(stored[...,0] | (stored[...,1]<<bits[...,0])).astype(np.uint8)
    frame=np.empty(audit.shape[:2],dtype=REPORT)
    frame["index"]=index
    frame["score"]=audit
    frame["extra"]=byte
    blob=frame.tobytes()
    received=np.frombuffer(blob,dtype=REPORT).reshape(frame.shape)
    low=received["extra"] & ((1 << bits[...,0])-1)
    high=received["extra"] >> bits[...,0]
    decoded=np.stack([low,high],axis=-1)-limits
    assert np.all(np.abs(decoded)<=limits)
    np.testing.assert_array_equal(decoded,code)
    np.testing.assert_array_equal(received["score"].view(np.uint64),audit.view(np.uint64))
    correction=np.einsum("nsij,nsj->nsi",matrix,decoded*step)
    return correction,decoded,value,received["score"],blob


def verify_cells(adjusted,winner,matrix,step,decoded,limit):
    columns=np.einsum("mi,nsih->nsmh",BASIS,matrix)
    differences=columns[:,:,:,None,:]-columns[:,:,None,:,:]
    protection=np.einsum("nsijh,nsh->nsij",np.abs(differences),step/2)
    protection=np.take_along_axis(protection[:,:,None],winner[...,None,None],axis=3)[...,0,:]
    gap=adjusted-np.take_along_axis(adjusted,winner[...,None],axis=3)
    competitors=np.arange(3)!=winner[...,None]
    return ((gap>protection+1e-12)|~competitors).all(axis=3) & (np.abs(decoded)<limit).all(axis=2)[:,:,None]


def batch(features,issued,anchor,target,moment,pilot,queries,start):
    p,w,l,lower,a,b,mean=score_coefficients(features,issued,anchor,moment,pilot)
    raw=(target[:,:18]-anchor[:,:18])[:,MASKS]
    r=raw-mean[:,MASKS]
    audit=a[:,None]+np.einsum("nsi,nsio->nso",raw,w)
    direct=np.einsum("nsi,nsio->nso",r,l)
    _,_,_,_,beta,remainder=report_geometry(w,l,lower)
    residual=np.einsum("nsi,nsio->nso",r,l-w @ beta)
    rotations,width,design_bound,choices=allocate(remainder)
    singular=np.linalg.svd(remainder,compute_uv=False)
    truth=((target[:,18:,None]-issued[:,18:])**2).mean(axis=1)
    direct_winner,_,direct_regret=choose(b[:,None]+direct,truth,queries)
    totals={"raw_query_regret":float(np.sum(p*direct_regret[:,:,1:].mean(axis=2)))}
    planned={}
    mask_frames=[]
    rank_shape=np.divide(singular[...,1],singular[...,0],out=np.zeros_like(p),where=singular[...,0]>0.)
    totals["mean_singular_ratio"]=float(np.sum(p*rank_shape))
    totals["same_adaptive_shape"]=float(np.sum(p*(choices[0]==choices[1])))
    for method,choice in zip(METHODS,choices):
        matrix,bits,limit,step,bound=thresholds(rotations,width,design_bound,choice)
        if method=="single8":
            step[...,0]=3*singular[...,0]/127
            actual_half=np.stack([step[...,0]/2,step[...,1]],axis=2)
            bound=np.einsum("nspi,nsi->nsp",np.abs(PAIRS@matrix),actual_half).max(axis=2)
        index=np.arange(start,start+len(target),dtype=np.uint32)[:,None]
        recovered,code,value,received_audit,blob=binary_packet(audit,index,residual,matrix,bits,limit,step)
        if method=="margin":
            # The original header and audit fields occupy exactly the first 20 bytes.
            mask_frames.append(blob)
            original=np.empty(p.shape,dtype=AUDIT)
            original["index"]=index
            original["score"]=audit
            prefix=np.frombuffer(blob,dtype=np.uint8).reshape(*p.shape,REPORT.itemsize)[...,:AUDIT.itemsize]
            assert np.ascontiguousarray(prefix).tobytes()==original.tobytes()
        audit_part=received_audit-a[:,None]-np.einsum("nsi,nsio->nso",mean[:,MASKS],w)
        reconstructed=(audit_part[:,:,None] @ beta)[:,:,0]+recovered
        error=reconstructed-direct
        np.testing.assert_allclose(error,recovered-residual,atol=3e-11,rtol=1e-10)
        scored=error @ BASIS.T
        worst=np.ptp(scored,axis=2)
        half_width=step*np.maximum(limit,1)
        box=(np.abs(value)<=half_width+1e-13).all(axis=2)
        np.testing.assert_array_less(worst[box],bound[box]+1e-11)
        if method not in ("fixed4","single8"):
            planned[method]=bound
        winner,adjusted,regret=choose(b[:,None]+reconstructed,truth,queries)
        exact=verify_cells(adjusted,winner,matrix,step,code,limit)
        assert not np.any(exact & (winner!=direct_winner))
        totals.update({
            f"{method}_max_offset":float(np.sum(p*worst)),
            f"{method}_bound":float(np.sum(p*bound)),
            f"{method}_coverage":float(np.sum(p*box)),
            f"{method}_outside_error":float(np.sum(p*(~box)*worst)),
            f"{method}_exact":float(np.sum(p*exact[:,:,1:].mean(axis=2))),
            f"{method}_regret":float(np.sum(p*regret[:,:,1:].mean(axis=2))),
            f"{method}_default":float(np.sum(p*regret[:,:,0])),
            f"{method}_mse":float(np.sum(p*np.sum(error**2,axis=2))),
            f"{method}_dropped":float(np.sum(p*(bits==0).any(axis=2))),
        })
    np.testing.assert_array_less(planned["margin"],planned["squared"]+1e-12)
    return totals,mask_frames[0]


def run(meta,features,issued,anchor,target,moment,pilot,queries):
    n=len(target)
    sums={}
    serial=sha256()
    for start in range(0,n,32):
        part=slice(start,start+32)
        result,frames=batch(features[part],issued[part],anchor[part],target[part],moment,pilot,queries,start)
        serial.update(frames)
        sums={k:sums.get(k,0.)+v for k,v in result.items()}
    meta.update(packet_sha256=serial.hexdigest(),frames=n*len(MASKS))
    return {**meta,**{key:v/n for key,v in sums.items()}}


def weather_worker(job):
    (group,site,year),path,fit,old,pilot,queries=job
    with gzip.open(path,"rt",encoding="ascii") as stream:
        header=stream.readline().split()
    row=dict(group=group,source=f"{site}-{year}",sha256=sha256(path.read_bytes()).hexdigest(),windows=0,board="")
    if not set(COLUMNS).issubset(header):
        return dict(**row,exclusion="missing weather column")
    record=read_weather(path,group,site,year)
    n=row["windows"]=record.metadata["observed"]
    if not n:
        return dict(**row,exclusion="no complete window")
    issued=model_pair(record,fit,old,restricted)
    anchor=issued[:,:,2]+np.asarray(old["moments"]["center"])
    return run(dict(**row,exclusion=""),record.features,issued,anchor,record.future,
               np.asarray(old["moments"]["covariance"]),pilot,queries)


def weather(lock):
    fit,old=[json.loads(p.read_text()) for p in (FIT,OLD)]
    pilot=calibration(fit,old)
    queries,_=query_costs(fit,old)
    keys=lock["weather"]
    ROOT.mkdir(parents=True,exist_ok=True)
    with ThreadPoolExecutor(max_workers=6) as pool:
        paths=list(pool.map(fetch,keys))
    jobs=[(key,path,fit,old,pilot,queries) for key,path in zip(keys,paths,strict=True)]
    with ProcessPoolExecutor(max_workers=4) as pool:
        return list(pool.map(weather_worker,jobs))


def gas_worker(job):
    board,group,path,full,reduced,indices,moment,pilot,queries=job
    with ZipFile(ARCHIVE) as archive:
        raw,_=series(archive,path)
    row=dict(group=group,source=Path(path).name,sha256=full["archive_sha256"],windows=len(raw),board=board)
    if not len(raw):
        return dict(**row,exclusion="no complete window")
    return run(dict(**row,exclusion=""),*prepare(raw,full,reduced,indices),moment,pilot,queries)


def gas():
    lock=json.loads(PHYSICAL.read_text())
    full,reduced=[json.loads(p.read_text()) for p in (TWIN,REDUCED)]
    for file in (TWIN,REDUCED):
        assert sha256(file.read_bytes()).hexdigest()==lock["parent_locks"][file.name]
    assert digest(ARCHIVE)==full["archive_sha256"]
    indices=lock["early_indices"]+lock["later_indices"]
    moment=np.asarray(full["moments"]["covariance"])[np.ix_(indices,indices)]
    with ZipFile(ARCHIVE) as archive:
        manifest=members(archive)
        raw,_=development(archive,manifest,lock["calibration_board"])
    cal=[prepare(x,full,reduced,indices) for x in raw]
    prefix=np.concatenate([f[:,:9] for f,_,_,_ in cal])
    scale=prefix.std(axis=0)
    residual=np.concatenate([y-a for _,_,a,y in cal])
    pilot=(prefix/scale,scale,residual)
    gaps=[]
    for _,f,_,y in cal:
        ordered=np.sort(((y[:,18:,None]-f[:,18:])**2).mean(axis=1),axis=1)
        gaps.append(ordered[:,1]-ordered[:,0])
    queries,_=query_from_gaps(np.concatenate(gaps))
    jobs=[(b,g,path,full,reduced,indices,moment,pilot,queries)
          for (b,g,_),path in sorted(manifest.items()) if b in lock["test_boards"]]
    with ProcessPoolExecutor(max_workers=4) as pool:
        return list(pool.map(gas_worker,jobs))


def summarize(rows,domain):
    valid=[r for r in rows if int(r["windows"])]
    groups=sorted({r["group"] for r in valid})
    keys=["raw_query_regret","mean_singular_ratio","same_adaptive_shape",
          *[f"{method}_{field}" for method in METHODS for field in
            ("max_offset","bound","coverage","outside_error","exact","regret","default","mse","dropped")]]
    def values(selected):
        return np.mean([[float(r[k]) for k in keys] for r in selected],axis=0)
    if domain=="physical":
        pooled=np.stack([np.mean([values([r for r in valid if r["group"]==g and int(r["board"])==b])
                                  for b in (3,4,5)],axis=0) for g in groups])
    else:
        pooled=np.stack([values([r for r in valid if r["group"]==g]) for g in groups])
    rng=np.random.default_rng(22017)
    sample=pooled[rng.integers(len(groups),size=(50000,len(groups)))].mean(axis=1)
    mean=dict(zip(keys,pooled.mean(axis=0).tolist()))
    compared={}
    for method in METHODS[1:]:
        i,j=keys.index("margin_max_offset"),keys.index(f"{method}_max_offset")
        compared[method]=dict(ratio=float(pooled[:,i].mean()/pooled[:,j].mean()),
                              interval=np.quantile(sample[:,i]/sample[:,j],[.025,.975]).tolist(),
                              groups_improved=int((pooled[:,i]<pooled[:,j]).sum()))
    count_gate=len(groups)==40 if domain=="physical" else len(groups)>=6
    result=dict(domain=domain,scheduled=len(rows),eligible=len(valid),clusters=len(groups),
                windows=sum(int(r["windows"]) for r in valid),packet_bytes=21,
                serialized_possible_frames=sum(int(r["frames"]) for r in valid),
                pooled=mean,margin_to_equal_byte_worst_fee=compared,
                primary_criterion_met=bool(count_gate and all(
                    c["ratio"]<=.99 and c["interval"][-1]<1 for c in compared.values())),
                exclusions={r["source"]:r["exclusion"] for r in rows if not int(r["windows"])})
    text=json.dumps(result,indent=2,allow_nan=False)+"\n"
    (OUT/f"native_margin_{domain}.json").write_text(text)
    print(text,end="",flush=True)


def controls():
    rng=np.random.default_rng(440)
    original=rng.normal(size=(128,3))
    error=rng.normal(size=(128,3))
    approximate=original+error
    chosen=error.argmin(axis=1)
    high=error.argmax(axis=1)
    forcing=np.full_like(error,100.)
    forcing[np.arange(len(error)),chosen]=0.
    forcing[np.arange(len(error)),high]=1e-9
    adjustment=forcing-approximate
    np.testing.assert_array_equal((approximate+adjustment).argmin(axis=1),chosen)
    regret=(original+adjustment)[np.arange(len(error)),chosen]-(original+adjustment).min(axis=1)
    np.testing.assert_allclose(regret,np.ptp(error,axis=1)-1e-9,atol=1e-12)
    remainder=rng.normal(size=(13,7,6,2))
    rotations,width,bounds,choices=allocate(remainder)
    for picks in choices:
        transform,bits,limit,step,bound=thresholds(rotations,width,bounds,picks)
        half=step*np.where(bits==0,1.,.5)
        exact=[]
        for sign in product((-1,1),repeat=2):
            err=np.einsum("nsij,nsj->nsi",transform,half*np.asarray(sign))
            exact.append(np.ptp(err @ BASIS.T,axis=2))
        np.testing.assert_allclose(bound,np.max(exact,axis=0),atol=1e-12)
        assert np.all(bits.sum(axis=2)==8)
    sharp=np.array([[1.,-.5,-.5],[1.,0.,-1.]])
    ratios=np.ptp(sharp,axis=1)/np.linalg.norm(sharp,axis=1)
    np.testing.assert_allclose(ratios,[np.sqrt(1.5),np.sqrt(2)])
    result={"worst_fee_supremum_examples":len(error),"corner_bound_checks":int(13*7*len(METHODS)),
            "sharp_spread_over_euclidean_endpoints":ratios.tolist(),
            "quantizer_shapes":[list(x) for x in SPLITS],"packet_bytes":REPORT.itemsize}
    text=json.dumps(result,indent=2,allow_nan=False)+"\n"
    (OUT/"native_margin_controls.json").write_text(text)
    print(text,end="")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("weather","physical","stats","controls"))
    args=parser.parse_args()
    if args.mode=="controls":
        controls()
        return
    if args.mode=="stats":
        for stage in ("weather","physical"):
            with (OUT/f"native_margin_{stage}_files.csv").open() as stream:
                summarize(list(csv.DictReader(stream)),stage)
        return
    lock=json.loads(LOCK.read_text())
    for name,digest_value in lock["parent_locks"].items():
        assert sha256((Path("configs/icml")/name).read_bytes()).hexdigest()==digest_value
    rows=weather(lock) if args.mode=="weather" else gas()
    with (OUT/f"native_margin_{args.mode}_files.csv").open("w",newline="") as stream:
        fields=list(dict.fromkeys(k for row in rows for k in row))
        writer=csv.DictWriter(stream,fields,lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    summarize(rows,args.mode)


if __name__=="__main__":
    main()
