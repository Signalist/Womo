"""Skip a whole booked bundle only when it cannot change the robust forecast choice."""
import argparse
import csv
from functools import lru_cache
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from act5_acquisition import DESIGN, OUT, ROOT, SCALE, contributions, fetch_record, issued, public_terms, revealed_gain


@lru_cache
def options(count):
    return np.array(list(combinations(range(6), count)))


def order(count, public):
    p, _, _, base, floor, gains = public
    candidate = options(count)
    lifted = contributions(gains, DESIGN) - floor[:, None]
    expected = (base + lifted[candidate].sum(axis=1)).min(axis=-1).max(axis=-1).sum(axis=-1)
    bundle = candidate[expected.argmax()]
    common_score = base.min(axis=-1)
    common_action = int(common_score.argmax())
    # Outcome indexed by a and choosing action a gives the sharp upper bound for that action.
    conditional = base + lifted[bundle].sum(axis=0)
    upper = np.stack([conditional[a,a] for a in range(3)]).min(axis=-1)
    gap = int(common_score[common_action] - np.delete(upper,common_action).max())
    return bundle, common_action, gap


def read_and_choose(public, bundle, read):
    p, _, hidden, base, floor, _ = public
    lower = base.copy()
    for k in bundle:
        observation = read(k)
        lower += contributions(revealed_gain(hidden[k], observation, p), DESIGN) - floor[k]
    scores = lower.min(axis=-1)
    action = int(scores.argmax())
    return action, int(scores[action])


def score_record(name, voltage):
    rows = []
    for start in range(0,len(voltage)-15,16):
        menu = issued(voltage[start:start+8])
        current = voltage[start+8]
        public = public_terms(menu, current[:7])
        p = public[0]
        def read(index):
            return current[7+4*index:11+4*index].reshape(-1)
        for count in (1,4):
            bundle, common, gap = order(count, public)
            skipped = gap>0
            if skipped:
                action = common
                surplus = int(public[3][action].min())
            else:
                action, surplus = read_and_choose(public, bundle, read)
            # Counterfactual always-buy evaluation after the service decision.
            baseline, full_surplus = read_and_choose(public,bundle,read)
            if baseline!=action or full_surplus<surplus:
                raise AssertionError((name,start,count,action,baseline,surplus,full_surplus))
            loss = abs(menu-current[...,None]).sum(axis=(0,1))
            future = voltage[start+12]
            mse = np.square((menu-future[...,None]).astype(float)/1000).mean(axis=(0,1))
            row = dict(record=name, start=start, cap=count, mask=int(sum(1<<int(k) for k in bundle)),
                       skipped=int(skipped), strict_margin=gap, provisional=p, common=common,
                       screened=action, always_buy=baseline, screened_surplus=surplus,
                       purchased_surplus=full_surplus, available_nv=int(loss[p]-loss.min()))
            for method,j in (("screened",action),("always_buy",baseline),("always_cancel",common),
                             ("provisional",p),("fixed8",2)):
                row[method+"_current_nv"] = int(loss[j])
                row[method+"_future_mse_uv2"] = float(mse[j])
            rows.append(row)
    return rows


def summarize(rows):
    n = len(rows)
    patterns = rows[0]["cap"]*4
    skipped = sum(r["skipped"] for r in rows)
    changed = [r for r in rows if r["screened"]!=r["common"]]
    def total(field):
        return sum(r[field] for r in rows)
    current = {k:total(k+"_current_nv")/(992000*n) for k in
               ("screened","always_buy","always_cancel","provisional","fixed8")}
    future = {k:total(k+"_future_mse_uv2")/n for k in current}
    return dict(windows=n, skipped=skipped, bought=n-skipped, action_changes=len(changed),
                optional_pattern_savings=skipped*patterns, optional_saving_fraction=skipped/n,
                total_pattern_savings_fraction=skipped*patterns/(n*(255+patterns)),
                always_buy_total_patterns=n*(255+patterns),
                kept_total_patterns=n*(255+patterns)-skipped*patterns,
                same_actions=all(r["screened"]==r["always_buy"] for r in rows),
                current_mae_uv=current, future_mse_uv2=future, actual_available_gain_nv=total("available_nv"),
                current_gain_at_changes_uv=(sum(r["always_cancel_current_nv"]-r["screened_current_nv"]
                                                for r in changed)/(992000*len(changed)) if changed else None),
                aggregate_surplus_uv_at_ten_percent={k:total(k+"_surplus")/(SCALE*992000*n)
                                                     for k in ("screened","purchased")},
                high_budget_usefulness_pass=(len(changed)>=.01*n and current["screened"]<current["always_cancel"]),
                low_budget_savings_pass=skipped>=.75*n)


def run(mirror):
    manifest = json.loads((ROOT/"configs/icml/act5_screen.json").read_text())
    rows = []
    for name in manifest["records"]:
        rows.extend(score_record(name,fetch_record(name,manifest,mirror,frames=500)))
    summary = {}
    for name in ("pooled",*sorted(manifest["records"])):
        records = [r for r in rows if name=="pooled" or r["record"]==name]
        summary[name] = {str(k):summarize([r for r in records if r["cap"]==k]) for k in (1,4)}
    with (OUT/"act5_screen.csv").open("w",newline="") as f:
        writer = csv.DictWriter(f,rows[0],lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    (OUT/"act5_screen.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
    print(summary["pooled"],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--mirror",type=Path)
    run(parser.parse_args().mirror)
