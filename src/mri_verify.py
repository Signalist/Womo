"""Recalculate held-out primary MRI scores with explicit eight-neighbour interpolation."""
import itertools
import json

import numpy as np
import pandas as pd

from mri_planes import LOCK, OUT, PLANES, read_series
from mri_source import selected


def verify(build, published):
    groups = selected(build)
    scans = {}
    for name, items in groups.items():
        if not name.startswith("2DPC_"):
            volume, origin, frame, normal, _, code = read_series(items)
            scans[code] = volume
    # Through-slice, increasing column and increasing row are the three encoding axes.
    directions = frame[:, [0, 2, 1]]
    directions = directions / np.linalg.norm(directions, axis=0)
    signed = directions * json.loads(LOCK.read_text())["signs"]
    dims = np.array(volume.shape[1:])
    comparisons = []
    for landmark in PLANES:
        names = [name for name in groups if landmark in name.split("_")]
        magname = next(n for n in names if "_P_" not in n)
        phasename = next(n for n in names if "_P_" in n)
        observed, first, step, _, _, _ = read_series(groups[phasename])
        bright, *_ = read_series(groups[magname])
        rows, cols = np.indices(observed.shape[-2:])
        center = first + rows[...,None]*step[:,1] + cols[...,None]*step[:,2]
        coords = (center-origin) @ np.linalg.inv(frame).T
        keep = np.all((coords>=0) & (coords<=dims-1),axis=2)
        coords = coords[keep]
        low = np.floor(coords).astype(int)
        frac = coords - low
        out = np.zeros((50,len(low),3))
        for corners in itertools.product((0,1),repeat=3):
            index = np.minimum(low+corners, dims-1)
            weight = np.where(corners, frac, 1-frac).prod(1)
            for axis, code in enumerate(("in","rl","fh")):
                out[:,:,axis] += weight*scans[code][:,index[:,0],index[:,1],index[:,2]]
        native = out.astype(np.float32)
        normal2 = np.cross(step[:,2],step[:,1])
        normal2 /= np.linalg.norm(normal2)
        direct = observed[:,0,keep].astype(float)
        magnitude = bright[:,0,keep]
        for t in range(0,50,10):
            power = magnitude[t:t+4].mean(0)
            candidate = power >= np.quantile(power,.7)
            speed = np.linalg.norm(native[t:t+4],axis=2).mean(0)
            region = candidate & (speed>=np.quantile(speed[candidate],.9))
            vector = native[t:t+10,region].astype(float) @ signed.T
            f = vector[3]
            d = (f-vector[2]) @ normal2
            g = f + d[:,None]*normal2
            full = np.mean((vector[4:]-f)**2 - (vector[4:]-g)**2)
            y = direct[t+4:t+10,region]
            scalar = np.mean((y-f@normal2)**2 - (y-g@normal2)**2)/3
            ref = published.loc[(build,landmark,t)]
            if region.sum() != ref.pixels:
                raise ValueError(f"Registration or mask differs at {(build,landmark,t)}")
            comparisons.extend((abs(ref.gap-full),abs(ref.measured_gap-scalar)))
    return comparisons


if __name__ == "__main__":
    rows = pd.read_csv(OUT/"mri_windows.csv").set_index(["build","plane","start"])
    error = []
    for model in ("m_c2","m_r"):
        error.extend(verify(model,rows))
    if max(error) > 2e-4:
        raise ValueError(f"Maximum squared velocity score disagreement {max(error)}")
    report = dict(primary_values=len(error),heldout_builds=2,maximum_difference=max(error),
                  shared_input="DICOM reader, source bytes and sign lock; separate image sampling and score calculations")
    (OUT/"mri_verification.json").write_text(json.dumps(report,indent=2)+"\n")
    print(report)
