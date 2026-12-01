"""Post-replay stress at specified noise shares, using exact affine risk scaling."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


OUT = Path("results/icml")


def balance():
    source = pd.read_csv(OUT/"native_colored_runs.csv.gz", float_precision="round_trip")
    result = {"post_replay_sensitivity": True, "by_noise_to_signal_mse": {}}
    rng = np.random.default_rng(403321)
    for noise_share in (1., 4.):
        devices = {}
        for device, data in source.groupby("noise_source", sort=True):
            loss = data.groupby(["strength","board","condition"])[["independent","coupling"]].mean()
            loss = loss.groupby(["strength","condition"]).mean()
            zero,unit = (loss.xs(s).to_numpy() for s in (0.,1.))
            added = unit-zero
            factor = noise_share*zero[:,0].mean()/added[:,0].mean()
            extended = zero+factor*added
            average = extended.mean(axis=0)
            np.testing.assert_allclose((average[0]-zero[:,0].mean())/zero[:,0].mean(),noise_share,rtol=1e-13)
            drawn = extended[rng.integers(len(extended),size=(50_000,len(extended)))].mean(axis=1)
            devices[device] = {
                "noise_multiplier":float(np.sqrt(factor)),
                "coupling_to_independent_rmse":float(np.sqrt(average[1]/average[0])),
                "conditional_interval":np.quantile(np.sqrt(drawn[:,1]/drawn[:,0]),[.025,.975]).tolist(),
            }
        median = float(np.median([r["coupling_to_independent_rmse"] for r in devices.values()]))
        result["by_noise_to_signal_mse"][str(noise_share)] = {"median_ratio":median,"devices":devices}
    (OUT/"native_colored_balance.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print({k:v["median_ratio"] for k,v in result["by_noise_to_signal_mse"].items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    balance()
