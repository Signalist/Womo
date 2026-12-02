"""Post hoc swap of joint-filter state and gain increments on identical panels."""
import csv
import json
from pathlib import Path

import numpy as np

from forecast_assimilation import FIRST, SIZE, joint_filter
from forecast_followthrough import CHOICE, FUTURE, RESULTS, cohort, later_losses
from observer import Filter
from world import N, SYSTEMS


def diagnose(system, index, config):
    data = cohort(system,FIRST,SIZE)
    observer = joint_filter(system,config,data)
    hidden = ~data["mask"][:,1].any(1)
    rng = np.random.default_rng(778011+index)
    panel = np.stack([rng.choice(np.flatnonzero(mask),4,replace=False) for mask in hidden])
    np.put_along_axis(hidden,panel,False,axis=1)
    with (RESULTS/f"forecast_assimilation_{system}.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert [int(r["episode"]) for r in rows] == list(range(FIRST,FIRST+SIZE))
    ids = np.flatnonzero([int(r["paid_future_cov"]) for r in rows])
    after = Filter(observer.phys,len(ids),"joint",**config["joint"])
    after.x = observer.x[ids].copy()
    after.p = observer.p[ids].copy()
    before = after.x.copy()
    mask = np.zeros((len(ids),N),bool)
    np.put_along_axis(mask,panel[ids],True,axis=1)
    after.update(np.where(mask,data["noisy"][ids,CHOICE],0),mask,None)
    full = after.x.copy()
    field_only = np.column_stack((full[:,:-1],before[:,-1]))
    gain_only = np.column_stack((before[:,:-1],full[:,-1]))
    original_losses = np.array([float(row["joint"]) for row in rows])
    result = {}
    for name,state in (("both",full),("field_only",field_only),("gain_only",gain_only),("none",before)):
        after.x = state
        predictions = after.forecast(data["a"][ids,CHOICE:FUTURE])[-1]
        loss = later_losses(data["x"][ids,FUTURE],hidden[ids],predictions[:,None])[:,0]
        if name in ("both","none"):
            column = "future_cov" if name=="both" else "joint"
            np.testing.assert_allclose(loss,[float(rows[i][column]) for i in ids],rtol=1e-12,atol=1e-14)
        gain = original_losses[ids]-loss
        result[name] = dict(relative_reduction=float(gain.sum()/original_losses.sum()),
                            helped=int(np.sum(gain>0)),hurt=int(np.sum(gain<0)))
    return result


def main():
    settings = json.loads(Path("configs/selected.json").read_text())
    result = {system:diagnose(system,index,settings[system]) for index,system in enumerate(SYSTEMS)}
    (RESULTS/"forecast_update_parts.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    main()
