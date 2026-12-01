"""Cross-check fixed-channel risk directly from native acceleration and matrix identities."""
import argparse
import hashlib
import json
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path("results/icml")
DATA = Path("data/packet_value")


def verify_archive(path, meta):
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    assert digest == json.loads(Path("configs/icml", meta).read_text())["sha256"]


def direct_risks(blocks, pilot, direction, midpoint):
    last = blocks[:, 31]
    history = (blocks[:, 16:32] - last[:, None]).reshape(-1, 48)
    features = np.column_stack((history, last))
    coefficients = np.asarray(pilot["coefficient"])
    d = (((features - pilot["mean"]) / pilot["scale"]) @ coefficients + pilot["intercept"]).reshape(-1, 2, 3)
    r = blocks[:, [35, 47]] - last[:, None]
    if midpoint:
        r -= .5 * d
    u, s, vh = np.linalg.svd(d, full_matrices=False)
    peak = np.argmax(abs(vh), axis=2)
    sign = np.sign(np.take_along_axis(vh, peak[:, :, None], axis=2))
    left = u * sign.transpose(0, 2, 1)
    right = vh * sign
    frame = left.transpose(0, 2, 1) @ r @ right.transpose(0, 2, 1)
    g = np.column_stack((frame[:, 0, 0] - frame[:, 1, 1], frame[:, 0, 1] + frame[:, 1, 0]))
    factor = s.prod(axis=1) / 9
    measure = {"orthogonal": g[:, 0]**2, "oblique": g[:, 1]**2, "three": (g*g).sum(axis=1)/2}
    if midpoint:
        h = np.asarray(direction)
        other = np.array([-h[1], h[0]])
        measure["shared_guarded"] = .75*(g@h)**2 + .25*(g@other)**2
    return {key: float(np.mean(factor * term)) for key, term in measure.items()}


def compare(records, expected, keys):
    observed = pd.DataFrame(records).set_index(keys)
    published = pd.read_csv(expected).set_index(keys)
    reference = published.loc[observed.index]
    np.testing.assert_array_equal(observed.windows, reference.windows)
    np.testing.assert_allclose(observed.mse, reference.mse, atol=3e-12, rtol=2e-11)
    return {"group_design_cells": len(observed), "max_abs_mse_error": float(abs(observed.mse-reference.mse).max())}


def geometry():
    """Verify the realizable frontier and physical-axis penalty in rotated rectangular frames."""
    from imu_audit import line_atoms
    rng = np.random.default_rng(63827)
    maximum = 0.
    for s in (np.array([1.,1.]),np.array([2.,.7]),np.array([8.,1.e-7])):
        u = np.linalg.qr(rng.normal(size=(7,2)))[0]
        v = np.linalg.qr(rng.normal(size=(5,2)))[0]
        d = (u*s)@v.T
        basis = np.array([[[1.,0.],[0.,-1.]], [[0.,1.],[1.,0.]]])
        modes = [*basis,np.eye(2),np.array([[0.,1.],[-1.,0.]])]
        for angle in (0.,.31,.89,np.pi/2):
            h = np.array([np.cos(angle),np.sin(angle)])
            perp = np.array([-h[1],h[0]])
            for kappa in (1.,1.5,2.):
                mix = kappa/2
                m = s.prod()*(mix*np.outer(h,h)+(1-mix)*np.outer(perp,perp))
                branches = [(weight*p,b) for axis,weight in ((h,mix),(perp,1-mix)) for p,b in line_atoms(s,axis)]
                prob = np.array([p for p,b in branches])
                atoms = np.array([s.sum()*np.outer(u@b,v@b) for p,b in branches])
                delta = (atoms-d).reshape(len(atoms),-1)
                np.testing.assert_allclose(prob@delta,0.,atol=1.e-13)
                cov = delta.T@(prob[:,None]*delta)
                np.testing.assert_allclose(np.linalg.eigvalsh(cov)[-1],kappa*s.prod(),atol=1.e-13)
                norm = np.sum(prob*np.square(atoms).sum(axis=(1,2)))
                np.testing.assert_allclose(norm,s.sum()**2)
                for mode in modes:
                    residual = u@mode@v.T
                    g = np.array([np.sum(mode*x) for x in basis])
                    pred = g@m@g
                    numeric = prob@np.square(delta@residual.ravel())
                    maximum = max(maximum,abs(numeric-pred))
                    np.testing.assert_allclose(numeric,pred,atol=1.e-13)
    for _ in range(100):
        d = rng.normal(size=(9,2))
        norm = np.linalg.norm(d,axis=0)
        p = norm/norm.sum()
        err = np.zeros((2,9,2))
        for k in range(2):
            err[k,:,k] = d[:,k]/p[k]
        err = (err-d).reshape(2,-1)
        eigen = np.linalg.eigvalsh(err.T@(p[:,None]*err))[-1]
        rho = (d[:,0]@d[:,1])/norm.prod()
        np.testing.assert_allclose(eigen/np.linalg.svd(d,compute_uv=False).prod(),2/np.sqrt(1-rho*rho))
    report = dict(rotated_constructions=36,residual_mode_checks=144,native_axis_checks=100,max_mode_variance_error=maximum)
    (ROOT/"channel_geometry_check.json").write_text(json.dumps(report,indent=2)+"\n")
    print(report)


def main():
    pilot = json.loads((ROOT/"imu_pilot.json").read_text())
    shared = json.loads((ROOT/"imu_transfer_lock.json").read_text())["frame_direction"]
    first = DATA/"hapt/hapt.zip"
    verify_archive(first, "hapt_source.json")
    grouped = {}
    with zipfile.ZipFile(first) as archive:
        participants = set(np.loadtxt(archive.open("Test/subject_id_test.txt"), dtype=int))
        for name in archive.namelist():
            match = re.fullmatch(r"RawData/acc_exp\d+_user(\d+)\.txt", name)
            if match and int(match[1]) in participants:
                raw = np.loadtxt(archive.open(name))
                grouped.setdefault(int(match[1]), []).append(raw[:len(raw)//64*64].reshape(-1,64,3))
    rows = []
    for subject, runs in grouped.items():
        blocks = np.concatenate(runs)
        for key, val in direct_risks(blocks, pilot, None, False).items():
            rows.append(dict(subject=subject, design=key, mse=val, windows=len(blocks)))
    subject_file = pd.read_csv(ROOT/"imu_subjects.csv")
    counts = pd.read_csv(ROOT/"imu_raw.csv.gz", usecols=["subject","design"]).value_counts().rename("windows")
    hapt = pd.DataFrame(rows).set_index(["subject","design"])
    same = subject_file.set_index(["subject","design"]).join(counts).loc[hapt.index]
    np.testing.assert_array_equal(hapt.windows, same.windows)
    np.testing.assert_allclose(hapt.mse, same.mse, rtol=2e-11, atol=3e-12)
    report = {"hapt": {"group_design_cells": len(hapt), "max_abs_mse_error": float(abs(hapt.mse-same.mse).max())}}
    outer = DATA/"pamap/pamap.zip"
    verify_archive(outer, "pamap_source.json")
    inner = DATA/"pamap/protocol-source.zip"
    with zipfile.ZipFile(outer) as archive:
        source, = [n for n in archive.namelist() if n.lower().endswith(".zip")]
        with archive.open(source) as packed, inner.open("rb") as unpacked:
            assert hashlib.file_digest(packed, "sha256").digest() == hashlib.file_digest(unpacked, "sha256").digest()
    rows = []
    with zipfile.ZipFile(inner) as archive:
        members = [n for n in archive.namelist() if re.search(r"/Protocol/subject\d+.dat$",n)]
        assert len(members) == 9
        for name in members:
            subject = int(Path(name).stem.removeprefix("subject"))
            fields = np.loadtxt(archive.open(name), usecols=(0,4,5,6,21,22,23,38,39,40))[::2]
            windows = fields[:len(fields)//64*64].reshape(-1,64,10)
            timing = np.all(abs(np.diff(windows[:,:48,0],axis=1)-.020) <= .002, axis=1)
            for j, place in enumerate(("hand","chest","ankle")):
                blocks = windows[:,:,1+3*j:4+3*j]/9.80665
                eligible = np.isfinite(blocks[:,[*range(32),35,47]]).all(axis=(1,2)) & timing
                for key,val in direct_risks(blocks[eligible], pilot, shared, True).items():
                    rows.append(dict(subject=subject,place=place,design=key,mse=val,windows=int(eligible.sum())))
    report["pamap"] = compare(rows, ROOT/"imu_transfer_subjects.csv", ["subject","place","design"])
    (ROOT/"imu_channel_verification.json").write_text(json.dumps(report,indent=2)+"\n")
    print(report)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--geometry-only",action="store_true")
    if parser.parse_args().geometry_only: geometry()
    else: main()
