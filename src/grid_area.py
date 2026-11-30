"""Verify sparse spatial scores against the full physical area on archived Well velocity fields."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from wake_fetch import CONFIG, digest
from wake_stats import OUT

PHASES = 16
PHASE_TABLE = OUT / "grid_area_phases.csv"


def read_velocity(entry, archive):
    keys = entry["sha256"]
    if archive:
        directory = "shear_flow_v2" if entry["dataset"] == "shear_flow" else "planetswe"
        with np.load(archive / directory / entry["archive_name"], allow_pickle=False) as z:
            fields = {key: z[key] for key in keys}
    else:
        import h5py
        from buoyancy_fetch import RemoteHDF5
        url = entry["source_url"]
        with requests.get(url, params={"metadata": "length"}, headers={"Range": "bytes=0-0"},
                          stream=True, timeout=(15, 45)) as response:
            response.raise_for_status()
            size = int(response.headers["Content-Range"].split("/")[-1])
        stream = RemoteHDF5({"url": url, "size": size})
        with h5py.File(stream, "r") as h:
            frames, case = entry["frames"], entry["trajectory"]
            fields = {key: h[f"dimensions/{key}"][:] for key in keys if key not in ("velocity", "time")}
            fields["time"] = h["dimensions/time"][frames]
            ds = h["t1_fields/velocity"]
            fields["velocity"] = np.stack([ds[case, i] for i in frames])
    for key, field in fields.items():
        if digest(np.ascontiguousarray(field).tobytes()) != keys[key]:
            raise ValueError(f"Unexpected {key} for {entry['archive_name']}")
    return fields


def phase_losses(archive):
    entries = json.loads((CONFIG / "grid_area_assets.json").read_text())
    rows = []
    for entry in entries:
        fields = read_velocity(entry, archive)
        first, middle, target = fields["velocity"].astype(float)
        dt0, dt1 = np.diff(fields["time"].astype(float))
        h, w = middle.shape[:2]
        if entry["dataset"] == "planetswe":
            # The ordered polar coordinate runs from south to north.
            theta = fields["theta"].astype(float)
            assert np.all(np.diff(theta) < 0) and len(theta) == h
            edges = np.r_[np.pi, (theta[:-1] + theta[1:]) / 2, 0.]
            row_area = np.diff(np.cos(edges)) / (2 * w)
        else:
            row_area = np.full(h, 1 / (h * w))
        area = np.broadcast_to(row_area[:, None], (h, w))
        assert np.isclose(area.sum(), 1.) and np.all(area > 0)
        forecasts = {"persistence": middle, "linear": middle + (dt1 / dt0) * (middle - first)}
        for model, pred in forecasts.items():
            mse = np.square(pred - target).mean(axis=-1)
            for phase in range(PHASES):
                i, j = divmod(phase, 4)
                s = np.s_[i::4, j::4]
                rows.append(dict(dataset=entry["dataset"], case=entry["archive_name"],
                                 model=model, phase=phase, area=area[s].sum(),
                                 weighted_sse=np.sum(area[s] * mse[s]), cells=mse[s].size, sse=mse[s].sum()))
    pd.DataFrame(rows).to_csv(PHASE_TABLE, index=False)


def summarize():
    rows = []
    phases = pd.read_csv(PHASE_TABLE, float_precision="round_trip")
    for (dataset, case, model), part in phases.groupby(["dataset", "case", "model"]):
        assert set(part.phase) == set(range(PHASES))
        for reserved in range(PHASES):
            available = part[part.phase != reserved]
            total_area = available.area.sum()
            exact = available.weighted_sse.sum() / total_area
            design = (PHASES - 1) * available.weighted_sse / total_area
            flat = available.sse.sum() / available.cells.sum()
            phase_ratio = (available.weighted_sse / available.area).mean()
            assert np.isclose(design.mean(), exact, rtol=1e-13, atol=0.)
            rows.append(dict(dataset=dataset, case=case, model=model, reserved=reserved,
                             hidden_area_mse=exact, relative_identity_error=abs(design.mean() / exact - 1),
                             flat_relative_bias=flat / exact - 1,
                             phase_ratio_relative_bias=phase_ratio / exact - 1))
    result = pd.DataFrame(rows)
    result.to_csv(OUT / "grid_area_checks.csv", index=False)
    summary = result.groupby("dataset")[["relative_identity_error", "flat_relative_bias",
                                          "phase_ratio_relative_bias"]].agg(["min", "max"])
    print(summary.to_string())
    scores=result.assign(flat_mse=result.hidden_area_mse*(1+result.flat_relative_bias))
    risks=scores.pivot(index=["dataset","case","reserved"],columns="model",values=["hidden_area_mse","flat_mse"])
    area=risks.hidden_area_mse.idxmin(axis=1)
    flat=risks.flat_mse.idxmin(axis=1)
    print(pd.crosstab([area.index.get_level_values("dataset"),area],flat,
                      rownames=["grid","lower area error"],colnames=["lower flat error"]).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["fields", "stats"])
    parser.add_argument("--archive", type=Path, help="Read existing public_fluids archives; default fetches pinned fields")
    args = parser.parse_args()
    if args.mode == "fields":
        phase_losses(args.archive)
    summarize()
