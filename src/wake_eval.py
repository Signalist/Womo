"""Forecast held-out measured cylinder wakes with the public RealPDEBench models."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

from wake_fetch import CONFIG, ROOT, clip_path

OUT = Path("results/icml")
MODELS = ("numerical", "finetune", "dmd", "persistence")
SHAPE = (20, 64, 128, 3)


class Forecast:
    def __init__(self, name):
        sys.path.insert(0, str((ROOT / "upstream").resolve()))
        from realpdebench.model.deeponet import DeepONet
        from realpdebench.model.dmd import DMD
        self.name = name
        self.mi, self.mo, self.si, self.so = torch.load(ROOT / "mean_std.pt", weights_only=True)
        assert (self.si > 0).all() and (self.so > 0).all()
        if name in ("numerical", "finetune"):
            model = DeepONet(SHAPE, SHAPE, 3, 3, p=128, dropout_rate=.1, device="cpu")
            checkpoint = torch.load(ROOT / (name + ".pth"), map_location="cpu", weights_only=True)
            model.load_state_dict(checkpoint["model_state_dict"], strict=True)
            self.model = model.eval()
        elif name == "dmd":
            self.model = DMD(n_modes=10, n_predict=20, input_feature=2, n_autoregressive=1)
        elif name != "persistence":
            raise ValueError(name)

    @torch.inference_mode()
    def __call__(self, history):
        assert history.shape == SHAPE
        if self.name == "persistence":
            return np.repeat(history[-1:], 20, axis=0)
        x = (torch.from_numpy(history)[None] - self.mi) / self.si
        pred = self.model(x)[0]
        channels = pred.shape[-1]
        native = (pred * self.so[:channels] + self.mo[:channels]).numpy()
        if channels == 2:
            native = np.concatenate((native, np.zeros_like(native[..., :1])), axis=-1)
        assert native.shape == SHAPE and np.isfinite(native).all()
        return native


def lattice(window_id):
    rows, cols = np.indices(SHAPE[1:3])
    return (rows % 4 == window_id % 4) & (cols % 4 == (2 * window_id + 1) % 4)


def forecasts(model, prefix, readings, mask):
    blind = model(prefix)
    self_history = np.concatenate([prefix[-10:], blind[:10]])
    measured_history = self_history.copy()
    measured_history[10:, mask, :2] = readings
    return {"blind": blind[10:, ..., :2], "self": model(self_history)[:10, ..., :2],
            "observed": model(measured_history)[:10, ..., :2]}


def score_case(job):
    case, names, threads = job
    torch.set_num_threads(threads)
    rows = []
    for name in names:
        model = Forecast(name)
        for index, clip in enumerate(case["clips"]):
            uv = np.load(clip_path(case, clip["start"]))
            mask = lattice(index)
            prefix = np.zeros(SHAPE, dtype=np.float32)
            prefix[..., :2] = uv[:20]
            # Truth at 30..39 is made available only after all forecasts are issued.
            estimates = forecasts(model, prefix, uv[20:30, mask], mask)
            truth = uv[30:40, ~mask].astype(np.float64)
            for policy, forecast in estimates.items():
                diff = forecast[:, ~mask].astype(np.float64) - truth
                ss = (diff**2).sum(axis=(0, 1))
                energy = (truth**2).sum(axis=(0, 1))
                rows.append(dict(re=case["re"], stratum=case["stratum"], start=clip["start"],
                                 model=name, policy=policy, sites=int((~mask).sum()),
                                 count=truth.size, sse_u=ss[0], sse_v=ss[1],
                                 energy_u=energy[0], energy_v=energy[1]))
    return rows


def run(workers, threads):
    cases = json.loads((CONFIG / "wake_windows.json").read_text())
    with ProcessPoolExecutor(workers) as pool:
        results = pool.map(score_case, ((c, MODELS, threads) for c in cases))
        rows = [row for cohort in results for row in cohort]
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / "wake_windows.csv.gz", index=False,
                              compression={"method": "gzip", "mtime": 0})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    run(args.workers, args.threads)
