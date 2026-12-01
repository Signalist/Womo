"""Retrospective application of the exact rank-three rule to the archived Cook Inlet scouts."""
import json

import h5py
import numpy as np
import pandas as pd

from channel_spectrum import exact_moments, finite_atoms, rank_three_exact, rank_three_masses, spectrum_bounds
from cook_decision import FIT, OUT, RAW, SCOUT, Record, contrasts


def main():
    model = json.loads(FIT.read_text())
    earlier = json.loads(SCOUT.read_text())["blocks"]
    rows = []
    with h5py.File(RAW, rdcc_nbytes=64 * 2**20) as file:
        record = Record(file)
        for block in earlier:
            x, last, beams = record.windows(block["start"], 2)
            for i, delta in enumerate(contrasts(x, model)):
                u, s, vh = np.linalg.svd(delta, full_matrices=False)
                residual = beams[i] @ record.w.T - last[i] - .5 * delta
                rotated = u.T @ residual @ vh.T
                law = rank_three_masses(s)
                p, atoms = finite_atoms(*law)
                realized, noise = exact_moments(*law)
                optimum = rank_three_exact(s)
                np.testing.assert_allclose(realized, optimum, rtol=1e-12)
                gap = 2 * np.mean(delta * residual)
                estimates = (2 / delta.size) * np.einsum("nij,ij->n", atoms, rotated)
                np.testing.assert_allclose(p @ estimates, gap, atol=1e-12)
                rows.append(dict(start=block["start"]+32*i, exact=optimum, lifted=spectrum_bounds(s)[1],
                                 noise_ratio=noise/s.sum()**2, score_mse=p @ (estimates-gap)**2))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "rank_three_field.csv", index=False)
    gains = df.exact / df.lifted
    changed = gains < 1-1e-10
    print("Field windows", len(df), "improved", changed.sum(), "median ratio on improved", gains[changed].median(),
          "RMSE", np.sqrt(df.score_mse.mean()), "largest noise ratio", df.noise_ratio.max())


if __name__ == "__main__":
    main()
