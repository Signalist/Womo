"""Prospective three-forecast menu verification on disjoint new station sites."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from joint_decode import MASKS
from joint_decode_data import Record, read_weather, weather_members
from joint_decode_experiment import AUDIT, forecast, locked_file, regressor
from native_menu import embedding, error_matrix, probabilities, solve
from ndbc_deployment import ROOT, fetch, records as deployment_members
from spectral_guard_experiment import STATIONS as OLD_STATIONS


OUT = Path("results/icml")
PROTOCOL = Path("configs/icml/native_menu.md")
FIT = PROTOCOL.with_name("native_menu_fit.json")
TABLE = OUT/"native_menu_sites.csv"
SUMMARY = OUT/"native_menu.json"
BASIS = np.array([[1.,1.],[-1.,1.],[0.,-2.]])/np.sqrt([2.,6.])
FIELDS = (0,1,2,9,10,11,12)
POLICIES = ("ip","guard","unrestricted","conditional")
YEAR = 2024
STATIONS = {
    "north_atlantic":("44011","44014","44041"),
    "western_atlantic":("41004","41009","41047"),
    "gulf":("42040","42056","42057"),
    "pacific_northwest":("46087","46088","46097"),
    "california":("46047","46053","46086"),
    "alaska":("46066","46070","46084"),
    "central_pacific":("51wh1","iloh1","nwwh1"),
    "great_lakes":("45013","45014","45161"),
}


def members():
    return [(region,site,YEAR) for region,sites in STATIONS.items() for site in sites]


def sources(keys):
    ROOT.mkdir(parents=True,exist_ok=True)
    with ThreadPoolExecutor(max_workers=6) as pool:
        paths = list(pool.map(fetch,keys))
    return [read_weather(path,*key) for path,key in zip(paths,keys)]


def signature():
    mods = ("native_menu","native_menu_weather","joint_decode","joint_decode_data",
            "joint_decode_experiment","ndbc_deployment","native_minimax","spectral_guard")
    files = [PROTOCOL,locked_file("weather"),*(Path("src")/f"{m}.py" for m in mods)]
    return {str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}


def restricted(source):
    return Record(source.metadata,source.features[:,FIELDS],source.persistence,source.future)


def fit(confirm=True):
    if confirm:
        old = {site for phase in ("training","pilot","test") for _,site,_ in weather_members(phase)}
        old |= set().union(*OLD_STATIONS.values())
        old |= {site for _,site,_ in deployment_members("test")}
        old |= {path.name[:5] for path in ROOT.glob("*.gz")}
        assert all(site not in old and not (ROOT/f"{site}h{year}.txt.gz").exists() for _,site,year in members())
    training = sources(list(weather_members("training")))
    output = {"signature":signature(),"test_sites":STATIONS,"year":YEAR,
              "reduced_model":regressor([restricted(s) for s in training]),
              "training":[s.metadata for s in training]}
    if confirm:
        with FIT.open("x") as stream:
            json.dump(output,stream,indent=2,allow_nan=False)
            stream.write("\n")
    return output


def scenario(source, lock, old):
    target = source.future[:,AUDIT]
    ridge = forecast(source,old["model"])[:,AUDIT]
    limited = forecast(restricted(source),lock["reduced_model"])[:,AUDIT]
    naive = source.persistence[:,AUDIT]
    f = np.stack([naive,limited,ridge],axis=-1)
    anchor = ridge+np.asarray(old["moments"]["center"])[:18]
    covariance = np.asarray(old["moments"]["covariance"])[:18,:18]
    residual = target-anchor
    d = -(f@BASIS)/9.
    dense = ((target[:,:,None]-f)**2).mean(axis=1)
    analytic_anchor = ((anchor[:,:,None]-f)**2).mean(axis=1)@BASIS
    exact = dense@BASIS
    np.testing.assert_allclose((residual[:,None,:]@d)[:,0]+analytic_anchor,exact,rtol=1e-11,atol=1e-11)
    return covariance,residual,d,dense,analytic_anchor,exact


def assess(source,lock,old):
    C,residual,d,dense,anchor,exact = scenario(source,lock,old)
    p = probabilities(d,C)
    ip,unrestricted,guard,step,rigid = solve(d,p,C)
    error_groups = {}
    best = np.argmin(dense,axis=1)
    chosen = {}
    summaries = {}
    for name,weights in (("ip",ip),("guard",guard),("unrestricted",unrestricted)):
        E = error_matrix(weights,d,p)
        error_groups[name] = np.linalg.eigvalsh(E@E.transpose(0,2,1))[:,-1]
        chosen[name] = anchor[:,None,:]+np.einsum("njio,nji->njo",weights,residual[:,MASKS])
        np.testing.assert_allclose((p[:,:,None]*chosen[name]).sum(axis=1),exact,atol=1e-11,rtol=1e-11)
        summaries[f"noise_{name}"] = float(np.mean(np.einsum("nj,njio,njio->n",p,weights,weights)))
    update = []
    for ids in MASKS:
        local = C[np.ix_(ids,ids)] + 1e-6*np.trace(C)/len(C)*np.eye(len(ids))
        update.append(np.einsum("ni,nio->no",residual[:,ids],np.linalg.solve(local,(C@d)[:,ids])))
    chosen["conditional"] = anchor[:,None,:]+np.stack(update,axis=1)
    for label,estimate in chosen.items():
        all_predicted = estimate@BASIS.T
        announcement = np.argmin(all_predicted,axis=-1)
        regrets = dense[np.arange(len(dense))[:,None],announcement]-dense.min(axis=1)[:,None]
        squared = (p*np.sum((estimate-exact[:,None])**2,axis=-1)).sum(axis=1)
        regret = (p*regrets).sum(axis=1)
        if label != "conditional":
            np.testing.assert_array_less(regret, np.sqrt(2*squared/3)+1e-11)
        summaries[f"sse_{label}"] = float(squared.mean())
        summaries[f"regret_{label}"] = float(regret.mean())
        summaries[f"mistake_{label}"] = float(np.mean((p*(announcement!=best[:,None])).sum(axis=1)))
    summaries.update({"radial_guard_ratio":float(np.max(error_groups["guard"]/error_groups["ip"])),
                      "unrestricted_variance":float(error_groups["unrestricted"].mean()),
                      "ip_variance":float(error_groups["ip"].mean()),"rigid_count":int(rigid.sum()),
                      "mean_step":float(step.mean())})
    return summaries


def summarize(table):
    valid = table.loc[table.windows.gt(0)]
    groups = valid.groupby("group").mean(numeric_only=True)
    pooled = groups.mean()
    seed = np.random.default_rng(128071)
    drawn = groups[["sse_guard","sse_ip"]].to_numpy()[seed.integers(len(groups),size=(50_000,len(groups)))].mean(axis=1)
    regret = groups[["regret_guard","regret_ip"]].to_numpy()
    regret_draw = regret[seed.integers(len(groups),size=(50_000,len(groups)))].mean(axis=1)
    ratios = np.sqrt(drawn[:,0]/drawn[:,1])
    ci = np.quantile(ratios,[.025,.975]).tolist()
    counts = int(valid.windows.sum())
    output = {
        "sites_scheduled":len(table),"sites_usable":len(valid),"groups":len(groups),
        "excluded_empty_sites":table.loc[table.windows.eq(0),"site"].tolist(),
        "windows":counts,"audit_rmse":{name:float(np.sqrt(pooled[f"sse_{name}"])) for name in POLICIES},
        "primary_ratio":float(np.sqrt(pooled.sse_guard/pooled.sse_ip)),"primary_region_interval":ci,
        "primary_confirmed":bool(ci[1]<1 and len(groups)>=6 and valid.radial_guard_ratio.max()<=1+5e-10),
        "selection_regret":{name:float(pooled[f"regret_{name}"]) for name in POLICIES},
        "guard_minus_ip_regret_region_interval":np.quantile(regret_draw[:,0]-regret_draw[:,1],[.025,.975]).tolist(),
        "selection_error":{name:float(pooled[f"mistake_{name}"]) for name in POLICIES},
        "white_noise_coefficient":{name:float(pooled[f"noise_{name}"]) for name in POLICIES[:-1]},
        "maximum_guard_worst_ratio":float(valid.radial_guard_ratio.max()),
        "mean_unrestricted_worst_ratio":float(pooled.unrestricted_variance/pooled.ip_variance),
        "rigid_count":int(valid.rigid_count.sum()),
        "guard_improved_regions":int((groups.sse_guard<groups.sse_ip).sum()),
    }
    payload = json.dumps(output,indent=2,allow_nan=False)+"\n"
    SUMMARY.write_text(payload)
    print(payload,end="")


def test():
    lock = json.loads(FIT.read_text())
    assert lock["signature"]==signature() and lock["test_sites"]=={k:list(v) for k,v in STATIONS.items()}
    old = json.loads(locked_file("weather").read_text())
    table = []
    for case in sources(members()):
        n = case.metadata["observed"]
        item = {"site":case.metadata["source"],"group":case.metadata["group"],"windows":n,
                "sha256":case.metadata["sha256"]}
        if n:
            item.update(assess(case,lock,old))
        table.append(item)
    frame = pd.DataFrame(table)
    frame.to_csv(TABLE,index=False)
    summarize(frame)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("fit","test","stats"))
    stage = parser.parse_args().stage
    if stage=="fit":
        fit()
    elif stage=="test":
        test()
    else:
        summarize(pd.read_csv(TABLE,float_precision="round_trip"))
