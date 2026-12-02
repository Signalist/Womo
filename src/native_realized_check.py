"""Independent prefix decoder and finite-population randomization diagnostic."""
import gzip
import json
from pathlib import Path

import numpy as np
from scipy.stats import hypergeom

from joint_decode_data import read_weather
from native_paid_bounds import ERR_TOL
from native_realized_certificate import RESULT, SOURCE, TAIL
from native_exchange_weather import model_pair
from native_triplet import FIT, OLD, restricted
from ndbc_deployment import COLUMNS, ROOT, fetch

OUTPUT = Path("results/icml/native_realized_check.json")


def raw_scores(records, year):
    ROOT.mkdir(parents=True, exist_ok=True)
    fit, old = [json.loads(p.read_text()) for p in (FIT,OLD)]
    cov = np.array(old["moments"]["covariance"])[:18,:18]
    transport = np.linalg.solve(cov[:12,:12], cov[:12,12:])
    remaining = cov[12:,12:] - cov[12:,:12] @ transport
    priority, error, future, sites = [], [], [], []
    for source in records:
        if source["key"][2] != year or source.get("unavailable"):
            continue
        key = source["key"]
        path = fetch(key)
        with gzip.open(path, "rt") as f:
            if not set(COLUMNS).issubset(f.readline().split()):
                continue
        record = read_weather(path,*key)
        if not len(record.features):
            continue
        issued = model_pair(record, fit, old, restricted)
        models = issued[:,:18]
        anchor = models[:,:,2] + np.asarray(old["moments"]["center"])[:18]
        obs = record.future[:,:12]
        conditional = anchor[:,12:] + (obs-anchor[:,:12]) @ transport
        filled = np.column_stack([obs,conditional])
        predicted = ((filled[:,:,None]-models)**2).mean(axis=1)
        chosen = predicted.argmin(axis=1)
        idx = np.arange(len(chosen))
        gaps = predicted-predicted[idx,chosen,None]
        direction = models[:,12:,:]-models[idx,12:,chosen][:,:,None]
        var = (4/18**2)*np.einsum("nki,kl,nli->ni",direction,remaining,direction)
        score = gaps/np.sqrt(np.maximum(var,1e-24))
        score[idx,chosen] = np.inf
        full = ((record.future[:,:18,None]-models)**2).mean(axis=1)
        priority.append(score.min(axis=1))
        error.append(full[idx,chosen]-full.min(axis=1)>ERR_TOL)
        later = ((record.future[:,18:27,None]-issued[:,18:27])**2).mean(axis=1)
        future.append(np.stack([later[idx,chosen], later[idx,full.argmin(axis=1)], later.min(axis=1)], axis=1))
        sites.append(np.full(len(full),key[1]))
    return tuple(np.concatenate(x) for x in (priority,error,future,sites))


def repeat(size, totals, counts, rng):
    draws = 10000
    hits = np.column_stack([rng.hypergeometric(k,size-k,n,size=draws)
                            for k,n in zip(totals,counts)])
    uppers = np.empty_like(hits)
    # Independent inversion using the order-statistic dual: index K by a grid.
    for j,n in enumerate(counts):
        for x in np.unique(hits[:,j]):
            candidates = np.arange(x, size-n+x+1)
            valid = hypergeom.cdf(x,size,candidates,n)>TAIL
            uppers[hits[:,j]==x,j] = candidates[valid][-1]
    ratio = np.minimum(1., hits.sum(axis=1)/uppers.max(axis=1))
    return dict(draws=draws, certificate_at_least_95=float(np.mean(ratio>=.95)),
                certificate_quantiles=np.quantile(ratio,[.025,.5,.975]).tolist(),
                observed_max_coverage=float(np.mean(uppers.max(axis=1)>=max(totals))))


def future_scores(later, sites, groups, paid, year):
    n = groups.size
    earlier, completed, oracle = later[:n].T
    decisions = {"four":earlier, "six":completed, "future_oracle":oracle}
    for name,selected in (("audit",np.concatenate(paid)), ("direct",groups[0])):
        loss = earlier.copy()
        loss[selected] = completed[selected]
        decisions[name] = loss
    unique, owners = np.unique(sites[:n], return_inverse=True)
    sizes = np.bincount(owners)
    means = {k: np.bincount(owners,weights=v)/sizes for k,v in decisions.items()}
    rng = np.random.default_rng(326911+year)
    draws = rng.integers(len(unique),size=(50000,len(unique)))
    paired = {}
    for name in ("four","direct"):
        ratio = 1.-means["audit"][draws].mean(axis=1)/means[name][draws].mean(axis=1)
        paired[name] = dict(relative_mse_reduction=float(1.-means["audit"].mean()/means[name].mean()),
                            interval=np.quantile(ratio,[.025,.975]).tolist())
    return dict(sites=len(unique), equal_site_future_mse={k:float(v.mean()) for k,v in means.items()},
                window_weighted_future_mse={k:float(v.mean()) for k,v in decisions.items()}, paired=paired)


def main():
    published=json.loads(RESULT.read_text())["years"]
    sources=json.loads(SOURCE.read_text())
    checked={}
    for year in (2010,2014):
        r=published[str(year)]
        margins,errors,later,sites=raw_scores(sources,year)
        size=len(errors)//4
        indices=np.argsort(margins[:4*size],kind="stable").reshape(4,size)
        totals=errors[indices].sum(axis=1)
        np.testing.assert_array_equal(totals,r["group_totals"])
        counts=r["policies"]["audit"]["purchases"]
        rng=np.random.default_rng(914132+year)
        paid=[rng.permutation(ids)[:n] for ids,n in zip(indices,counts)]
        observed=[int(errors[idx].sum()) for idx in paid]
        assert observed==r["policies"]["audit"]["observed_hits"]
        checked[str(year)]=dict(independent_group_totals=totals.tolist(),independent_paid_hits=observed,
                                repeated_draws=repeat(size,totals,counts,np.random.default_rng(993102+year)),
                                later_hours=future_scores(later,sites,indices,paid,year))
    OUTPUT.write_text(json.dumps(checked,indent=2)+"\n")


if __name__=="__main__":
    main()
