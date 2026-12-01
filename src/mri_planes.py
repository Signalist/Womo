"""Compare a genuinely acquired through-plane PC-MRI readout to a volumetric forecast score."""
import argparse
import io
import itertools
import json
import re

import numpy as np
import pandas as pd
from scipy.ndimage import map_coordinates

from acoustic_audit import OUT, seal
from channel_spectrum import finite_atoms, lifted, rank_three_masses
from mri_source import selected, series

LOCK = OUT / "mri_calibration.json"
TAGS = ["ImageOrientationPatient","ImagePositionPatient","PixelSpacing","TriggerTime","SequenceName",
        "RescaleSlope","RescaleIntercept","PixelData","BitsAllocated","BitsStored","HighBit",
        "PixelRepresentation","Rows","Columns","PhotometricInterpretation","SamplesPerPixel"]
PLANES = ["AAO","BCT","BRANCH","DAO","INLET","LSA","OUTLET"]


def read_series(items):
    import pydicom

    frames = {}
    positions = {}
    for buf in series(items):
        h = pydicom.dcmread(io.BytesIO(buf), specific_tags=TAGS)
        pos = np.asarray(h.ImagePositionPatient, dtype=float)
        orient = np.array(h.ImageOrientationPatient, dtype=float).reshape(2, 3)
        normal = np.cross(*orient)
        z = round(float(normal @ pos), 3)
        trigger = float(h.TriggerTime)
        pixels = h.pixel_array.astype(np.float32)
        match = re.search(r'v(\d+)(in|rl|fh)$', h.SequenceName)
        if match:
            pixels = (pixels * float(h.RescaleSlope) + float(h.RescaleIntercept)) * (int(match[1])/4096)
        if (trigger,z) in frames:
            raise ValueError("Duplicate phase and slice")
        frames[trigger,z] = pixels
        positions[z] = pos
    times = sorted({key[0] for key in frames})
    zs = sorted(positions)
    if len(times) != 50:
        raise ValueError(f"Expected 50 phases; got {len(times)}")
    volume = np.stack([np.stack([frames[t,z] for z in zs]) for t in times])
    step = (positions[zs[-1]]-positions[zs[0]])/(len(zs)-1) if len(zs)>1 else normal
    affine = np.column_stack((step, orient[1]*float(h.PixelSpacing[0]), orient[0]*float(h.PixelSpacing[1])))
    for i,z in enumerate(zs):
        np.testing.assert_allclose(positions[z], positions[zs[0]]+i*step, atol=.01)
    return volume, positions[zs[0]], affine, normal, times, match[2] if match else "magnitude"


def plane_windows(model):
    groups = selected(model)
    volumes = {}
    for name, items in groups.items():
        if name.startswith("2DPC"):
            continue
        field, origin, affine, normal, times, axis = read_series(items)
        if volumes:
            np.testing.assert_allclose(origin, geo[0], atol=.01)
            np.testing.assert_allclose(affine, geo[1], atol=.01)
            np.testing.assert_allclose(times, geo[2], atol=.01)
        geo = origin, affine, times
        volumes[axis] = field
    if sorted(volumes) != ["fh","in","rl"]:
        raise ValueError("Missing encoded component")
    # Each column maps one native 4D channel into the DICOM patient frame.
    rotation = np.column_stack((normal, affine[:,2]/np.linalg.norm(affine[:,2]), affine[:,1]/np.linalg.norm(affine[:,1])))
    for plane in PLANES:
        parts = [k for k in groups if k.startswith("2DPC") and plane in k.split("_")]
        mag, phase = sorted(parts, key=lambda name: "_P_" in name)
        scalar, base, steps, axis, clock, suffix = read_series(groups[phase])
        intensity, base_m, steps_m, _, clock_m, suffix_m = read_series(groups[mag])
        np.testing.assert_allclose(steps, steps_m, atol=.01)
        np.testing.assert_allclose(base, base_m, atol=.01)
        np.testing.assert_allclose(clock, clock_m, atol=.01)
        if suffix != "in" or suffix_m != "magnitude":
            raise ValueError("Expected separately acquired through-plane scout")
        height, width = scalar.shape[-2:]
        row, col = np.indices((height, width)).reshape(2,-1)
        world = base[:,None] + steps[:,1:] @ np.stack((row,col))
        ijk = np.linalg.solve(geo[1], world-geo[0][:,None])
        shape = np.array(volumes["in"].shape[1:])
        inside = ((ijk>=0) & (ijk<=shape[:,None]-1)).all(0)
        if not inside.any():
            raise ValueError("No common field of view")
        coords = ijk[:,inside]
        vec = np.stack([[map_coordinates(volumes[k][t],coords,order=1,prefilter=False)
                         for t in range(50)] for k in ("in","rl","fh")], axis=-1)
        scalar = scalar.reshape(50,-1)[:,inside]
        intensity = intensity.reshape(50,-1)[:,inside]
        for t in range(0,50,10):
            magnitude = intensity[t:t+4].mean(0)
            bright = magnitude >= np.quantile(magnitude,.7)
            speed = np.linalg.norm(vec[t:t+4], axis=-1).mean(0)
            roi = bright & (speed >= np.quantile(speed[bright],.9))
            yield plane, t, rotation.T@axis, vec[t:t+10,roi].astype(float), scalar[t:t+10,roi].astype(float)


def primary(v, direct, q):
    normal = v @ q
    delta = normal[3]-normal[2]
    f = normal[3]
    diff = delta[None]
    predicted = f+diff
    gap = np.mean(diff*(2*normal[4:] - f - predicted))/3
    measured = np.mean(diff*(2*direct[4:] - f - predicted))/3
    truth = v[4:]-v[3]
    direct_gap = np.mean(truth**2-(truth-delta[None,:,None]*q)**2)
    np.testing.assert_allclose(direct_gap, gap, rtol=1e-9, atol=1e-8)
    return float(gap), float(measured)


def fit():
    errors = {}
    gaps = {}
    signs = list(itertools.product((-1,1),repeat=3))
    for plane,t,q,v,direct in plane_windows("m_c1"):
        for sign in signs:
            axis=q*sign
            residual=v[4:]@axis-direct[4:]
            errors.setdefault(sign,[]).append(float(np.mean(residual**2)))
            gaps.setdefault(sign,[]).append(primary(v,direct,axis)[0])
    best = min(signs,key=lambda s:np.mean(errors[s]))
    seal(LOCK,dict(signs=list(best), pilot_changes_model=bool(np.mean(gaps[best])>0),
                   candidate_mean_mse=[dict(sign=list(s),mse=float(np.mean(errors[s]))) for s in signs],
                   windows=len(errors[best])))


def secondary(v):
    y = v[4:]
    d = np.broadcast_to(v[3]-v[2],y.shape).reshape(-1,3)
    r = (y-v[3]-.5*(v[3]-v[2])).reshape(-1,3)
    gap = 2*np.mean(r*d)
    u,s,vh = np.linalg.svd(d,full_matrices=False)
    j = u.T@r@vh.T
    rules = {}
    for name,law in [("exact",rank_three_masses(s)),("lifted",lifted(s)),("balanced",(np.ones(1),s[None]))]:
        p,atoms=finite_atoms(*law)
        rules[name] = p, (2/d.size)*np.einsum('nij,ij->n',atoms,j)
    lead = (2*r*d).reshape(y.shape).mean((1,2))
    rules['sparse_times'] = np.full(9,1/9), ((lead[:3,None]+lead[None,3:])/2).ravel()
    scores = {}
    for name,(p,vals) in rules.items():
        np.testing.assert_allclose(p@vals,gap,rtol=1e-9,atol=1e-8)
        scores[name+'_mse']=float(p@(vals-gap)**2)
        scores[name+'_regret']=float(abs(gap)*(p@((vals>0)!=(gap>0))))
    return scores


def test():
    model=json.loads(LOCK.read_text())
    rows=[]
    for build in ('m_c1','m_c2','m_r'):
        for plane,t,q,v,observed in plane_windows(build):
            axis=q*model['signs']
            expected=v[4:]@axis
            gap,measured=primary(v,observed,axis)
            e=expected.ravel();o=observed[4:].ravel()
            rows.append(dict(build=build,plane=plane,start=t,pixels=v.shape[1],gap=gap,measured_gap=measured,
                direct_mse=np.mean((e-o)**2),n=len(e),sum_x=e.sum(),sum_y=o.sum(),xx=e@e,yy=o@o,xy=e@o,
                **secondary(v)))
    pd.DataFrame(rows).to_csv(OUT/'mri_windows.csv',index=False)


def stats():
    df=pd.read_csv(OUT/'mri_windows.csv')
    change=json.loads(LOCK.read_text())['pilot_changes_model']
    rows=[]
    for build,g in df.groupby('build'):
        delta=g.measured_gap-g.gap
        n,x,y,xx,yy,xy=g[['n','sum_x','sum_y','xx','yy','xy']].sum()
        row=dict(build=build,windows=len(g),planes=g.plane.nunique(),correction_wins=int((g.gap>0).sum()),
                 fixed_agreed=int(((g.gap>0)==change).sum()),gap_rmse=np.sqrt(np.mean(delta**2)),
                 bias=delta.mean(),agreed=int(((g.gap>0)==(g.measured_gap>0)).sum()),
                 separate_regret=np.mean(abs(g.gap)*((g.gap>0)!=(g.measured_gap>0))),
                 persistence_regret=np.maximum(g.gap,0).mean(),fixed_regret=np.mean(abs(g.gap)*((g.gap>0)!=change)),
                 scalar_rmse=np.sqrt(np.average(g.direct_mse,weights=g.n)),
                 correlation=(xy-x*y/n)/np.sqrt((xx-x*x/n)*(yy-y*y/n)))
        for name in ('exact','lifted','balanced','sparse_times'):
            row[name+'_rmse']=np.sqrt(g[name+'_mse'].mean())
            row[name+'_regret']=g[name+'_regret'].mean()
        rows.append(row)
    out=pd.DataFrame(rows)
    out.to_csv(OUT/'mri_summary.csv',index=False)
    print(out.to_string(index=False))


if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=('fit','test','stats'))
    stage=p.parse_args().stage
    {'fit':fit,'test':test,'stats':stats}[stage]()
