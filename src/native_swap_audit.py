"""Audit individual-window oracle yield with one randomized exchange."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import requests

from native_paid_bounds import ERR_TOL, archive_windows
from native_realized_certificate import upper_total

CONFIG = Path("configs/icml")
CACHE = Path("cache/icml/native_swap_fields")
RESULT = Path("results/icml/native_swap_audit.json")
DOMAINS = ("weather", "shear_flow", "planetswe")


def velocity(row):
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / row["filename"]
    if not path.exists():
        dtype = np.dtype(row["dtype"])
        shape = row["frame_shape"]
        length = dtype.itemsize * int(np.prod(shape))
        fields = []
        for start in row["byte_starts"]:
            end = start + length - 1
            headers = {"Range":f"bytes={start}-{end}", "Accept-Encoding":"identity"}
            if row["source_etag"]:
                headers["If-Match"] = row["source_etag"]
            url = row["source_url"] + f"?download=true&fluid_frame={start}"
            with requests.get(url, headers=headers, stream=True, timeout=60) as reply:
                reply.raise_for_status()
                span = f"bytes {start}-{end}/{row['file_bytes']}"
                if reply.status_code != 206 or reply.headers.get("Content-Range") != span:
                    raise ValueError("Publisher returned a different range")
                raw = reply.raw.read(length + 1)
            fields.append(np.frombuffer(raw,dtype=dtype).reshape(shape))
        data = np.stack(fields)
        if sha256(data.tobytes()).hexdigest() != row["sha256"]:
            raise ValueError("Velocity data do not match the frozen source")
        with NamedTemporaryFile(dir=CACHE, suffix=".npy", delete=False) as tmp:
            np.save(tmp, data)
        Path(tmp.name).replace(path)
    data = np.load(path,allow_pickle=False)
    if sha256(data.tobytes()).hexdigest() != row["sha256"]:
        raise ValueError("Cached fields failed verification")
    return data


def field_forecasts(data):
    # Independent tiles use the two issued frames as common forecast context.
    patches = (data.astype(np.float64).reshape(3,32,8,64,8,2)
               .transpose(1,3,0,2,4,5).reshape(-1,3,8,8,2))
    earlier, now, target = patches.transpose(1,0,2,3,4)
    increments = np.array([0.,.5,1.])
    forecasts = now[...,None] + (now-earlier)[...,None]*increments
    return forecasts,target


def field_rank(forecasts,target):
    visible = target[:,1::4,1::4]
    probe_loss = ((forecasts[:,1::4,1::4]-visible[...,None])**2).mean(axis=3).reshape(-1,4,3)
    winner = probe_loss.mean(axis=1).argmin(axis=1)
    selected = np.take_along_axis(probe_loss,winner[:,None,None],axis=2)
    diffs = probe_loss-selected
    margin = diffs.mean(axis=1)/(diffs.std(axis=1,ddof=1)/2+1e-12)
    margin[np.arange(len(winner)),winner] = np.inf
    return margin.min(axis=1),winner


def field_scores(data):
    forecasts,target = field_forecasts(data)
    margin,winner = field_rank(forecasts,target)
    full = ((forecasts-target[...,None])**2).mean(axis=(1,2,3))
    return margin, full[np.arange(len(winner)),winner]-full.min(axis=1)


def audit(scores, loss, seed, prefix, full):
    size = len(scores)//4
    n = 4*size
    order = np.argsort(scores[:n],kind="stable")
    groups = (order[:size], order[size:])
    swapped = int(np.ceil(.08*size))
    counts = (size-swapped,swapped)
    rng = np.random.default_rng(seed)
    paid = [rng.choice(ids,c,replace=False) for ids,c in zip(groups,counts)]
    positive = loss[:n] > ERR_TOL
    hits = [int(positive[idx].sum()) for idx in paid]
    upper = [upper_total(len(ids),c,x,tail=.05/6) for ids,c,x in zip(groups,counts,hits)]
    corrected = sum(hits)
    # All oracle denominators are increasing in both unknown group totals.
    radii = [0,size//20,size//4,size]
    cert = {}
    for d in radii:
        bound = min(size,upper[0]+d,sum(upper))
        cert[str(d)] = min(1.,corrected/bound) if bound else 1.
    # Revealed census for retrospective verification only.
    totals = [int(positive[ids].sum()) for ids in groups]
    best = min(size,sum(totals))
    direct = totals[0]
    oracle = {str(d): min(size,totals[0]+d,sum(totals)) for d in radii}
    return dict(windows=n, trimmed=len(scores)-n, completion_budget=size, exchange_count=swapped,
                read_sites=n*prefix+size*(full-prefix), full_sites=n*full, purchased_hits=hits,
                upper_totals=upper, certified=cert, corrections=corrected, bare_certificate=corrected/size,
                group_totals=totals, oracle_counts=oracle, census_covered=all(k<=u for k,u in zip(totals,upper)),
                oracle_fraction=corrected/best if best else None, direct_corrections=direct,
                direct_certificate=direct/size, direct_oracle_fraction=direct/best if best else None,
                residual_excess_mse=float((loss[:n].sum()-loss[np.concatenate(paid)].sum())/n),
                direct_residual_excess_mse=float(loss[groups[1]].sum()/n),
                passes=bool(cert[str(size)]>=.50 and cert[str(size)]>=direct/size+.05 and corrected>=.9*direct))


def run():
    result = {}
    weather = json.loads((CONFIG/"native_swap_weather.json").read_text())
    sources, scores, loss = archive_windows(weather,2024)
    result["weather"] = dict(**audit(scores,loss,571104,4,6), eligible_sites=sum(bool(x.get("windows")) for x in sources),
                             sources=sources)
    files = json.loads((CONFIG/"native_swap_fields.json").read_text())
    for i,domain in enumerate(DOMAINS[1:],1):
        rows = [r for r in files if r["dataset"]==domain]
        assert len(rows)==4
        scores,loss = (np.concatenate(x) for x in zip(*(field_scores(velocity(r)) for r in rows)))
        result[domain] = dict(**audit(scores,loss,571104+i,4,64),sources=[r["sha256"] for r in rows])
    result["joint_gate"] = all(result[d]["passes"] for d in DOMAINS)
    RESULT.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=("run","stats"))
    if parser.parse_args().action=="run":
        run()
    result=json.loads(RESULT.read_text())
    for domain in DOMAINS:
        print(domain,{k:v for k,v in result[domain].items() if k!="sources"})
