"""Independent unrestricted conic comparisons for the two-branch rank-three formula."""
from itertools import combinations_with_replacement

import numpy as np
import pandas as pd

from channel_spectrum import finite_atoms, rank_three_exact, rank_three_masses
from spectrum_audit import OUT, rank_three_optimum


def main():
    cases = [("grid", (1., b/10, c/10)) for c, b in combinations_with_replacement(range(1, 11), 2)]
    rng = np.random.default_rng(94172)
    for pair in rng.uniform(.1, 1., (30, 2)):
        cases.append(("off_grid", (1., max(pair), min(pair))))
    transition = 1.5 / (1 + 1 / np.sqrt(2))
    for offset in (-1e-6, 0., 1e-6):
        cases.extend([("near_flat", (1., 1., .8 + offset)), ("half", (1., .6, .3 + offset)),
                      ("transition", (1., transition + offset, transition + offset))])
    rows = []
    for group, s in cases:
        optimum = rank_three_exact(s)
        p, atoms = finite_atoms(*rank_three_masses(s))
        entries = atoms.reshape(len(atoms), 9)
        np.testing.assert_allclose(p.sum(), 1., atol=1e-12)
        np.testing.assert_allclose((p @ entries).reshape(3, 3), np.diag(s), atol=1e-12)
        centered = entries - p @ entries
        realized = np.linalg.eigvalsh(centered.T @ (p[:, None] * centered))[-1]
        np.testing.assert_allclose(realized, optimum, rtol=1e-12, atol=1e-12)
        numerical, status = rank_three_optimum(s)
        a, b, c = np.maximum(2 * np.array([s[0]*s[1], s[0]*s[2], s[1]*s[2]]) / optimum - 1, 0)
        regime = "star" if c * np.hypot(a, b) <= a*b else "triangle"
        np.testing.assert_allclose(rank_three_exact(np.array(s) * .013), optimum * .013**2, rtol=1e-12)
        rows.append(dict(group=group, s1=s[0], s2=s[1], s3=s[2], regime=regime, exact=optimum, realized=realized,
                         unrestricted=numerical, difference=abs(optimum-numerical), status=status))
    result = pd.DataFrame(rows)
    result.to_csv(OUT / "rank_three_validation.csv", index=False)
    print(result.groupby("regime").difference.agg(["count", "max"]))
    np.testing.assert_allclose(rank_three_exact([1, 1, 1]), 1.2, atol=1e-13)
    assert result.difference.max() < 3e-6
    lab = pd.read_csv(OUT / "acoustic_spectra.csv")
    data = pd.read_csv(OUT / "acoustic_windows.csv.gz")
    lab = lab.merge(data[(data.cell == 11) & (data.design == "native_minimax")], on="start", validate="one_to_one")
    s = lab[["s1", "s2", "s3"]].to_numpy()
    ratio = np.array([rank_three_exact(row) / (row[0]*row[1]) for row in s])
    error = np.max(abs(ratio - lab.relative_to_first_two))
    print("Lab spectra", len(s), "maximum difference in normalized optimum", error)
    assert error < 3e-6


if __name__ == "__main__":
    main()
