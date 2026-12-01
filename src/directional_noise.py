"""Exact three-setting rank-two readouts with directional noise, with moment checks."""

import argparse
import csv
from itertools import combinations
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar

from channel_spectrum import lifted


OUT = Path("results/icml")
SEED = 63197


def geometry(contrast, noise):
    left, scales, right_t = np.linalg.svd(contrast, full_matrices=False)
    left, right = left[:, :2], right_t[:2].T
    in_plane = right.T @ noise @ right
    eigvals, eigvecs = np.linalg.eigh(in_plane)
    return left, scales[:2], right, eigvals, eigvecs


def physical_settings(contrast, noise, radius):
    """Return probabilities, unit sensing directions and temporal decoder rows."""
    _, _, right, variances, basis = geometry(contrast, noise)
    metric = radius ** 2 + 2 * variances
    return preconditioned_settings(contrast, right, basis, metric)


def preconditioned_settings(contrast, right, basis, metric):
    physical = right @ basis
    weighted = (contrast @ physical) * np.sqrt(metric)
    left, spectrum, whitened_t = np.linalg.svd(weighted, full_matrices=False)
    probabilities, masses = lifted(spectrum)
    root = np.sqrt(masses)
    factors = np.stack([root[0], root[1], root[1] * [1, -1]])
    probabilities = np.array([probabilities[0], probabilities[1] / 2, probabilities[1] / 2])
    projected_factors = ((factors @ whitened_t) / np.sqrt(metric)) @ physical.T
    norms = np.linalg.norm(projected_factors, axis=1)
    return probabilities, projected_factors / norms[:, None], (factors @ left.T) * norms[:, None]


def atom_moments(probabilities, directions, decoders, contrast, noise):
    if np.any(probabilities <= 0):
        raise ValueError("Nonpositive settings probability")
    np.testing.assert_allclose(probabilities.sum(), 1, atol=3e-15)
    np.testing.assert_allclose(np.linalg.norm(directions, axis=1), 1, atol=3e-15)
    atoms = decoders[:, :, None] * directions[:, None, :]
    centered = (atoms - contrast).reshape(len(atoms), -1)
    covariance = (centered.T * probabilities) @ centered
    noise_variance = np.einsum("ij,ij->i", directions @ noise, directions)
    noise_cost = probabilities @ (noise_variance * (decoders ** 2).sum(axis=1))
    return float(np.linalg.eigvalsh(covariance)[-1]), float(noise_cost), float(
        np.max(np.abs(np.einsum("i,ijk->jk", probabilities, atoms) - contrast))
    )


def base_noise(contrast, noise):
    return float(np.sum((contrast @ noise) * contrast))


def risk_formula(contrast, noise, radius, settings=3):
    _, singular, _, variances, _ = geometry(contrast, noise)
    rho = float(np.prod(singular))
    metric = radius ** 2 + 2 * variances if settings == 3 else 2 * (radius ** 2 + variances)
    return base_noise(contrast, noise) + rho * float(np.sqrt(np.prod(metric)))


def frontier_ratio(rho, variances, cap):
    if cap < rho * (1 - 1e-13):
        raise ValueError("Residual budget is below the noiseless optimum")
    return min(np.sqrt(variances[1] / variances[0]), ratio_from_cap(cap, rho))


def two_settings(left, scales, right, basis, ratio):
    # The covariance direction has determinant -rho. Its two rank-one intersections
    # with the affine mean have roots of product -1, so a centered lottery has variance one.
    signed_basis = basis.copy()
    if np.linalg.det(signed_basis) < 0:
        signed_basis[:, 0] *= -1
    rho = float(np.prod(scales))
    loading = np.diag([np.sqrt(rho * ratio), -np.sqrt(rho / ratio)]) @ signed_basis.T
    linear_term = float((scales[::-1] @ loading.diagonal()) / rho)
    large_root = (abs(linear_term) + np.hypot(linear_term, 2)) / 2
    negative, positive = (-1 / large_root, large_root) if linear_term >= 0 else (-large_root, 1 / large_root)
    probabilities = np.array([positive, -negative]) / (positive - negative)
    atoms = [left @ (np.diag(scales) + root * loading) @ right.T for root in (negative, positive)]
    directions, decoders = [], []
    for atom in atoms:
        a, sigma, q = np.linalg.svd(atom, full_matrices=False)
        if sigma[1] > 1e-12 * sigma[0]:
            raise ValueError("Determinant root did not produce a rank-one atom")
        directions.append(q[0])
        decoders.append(a[:, 0] * sigma[0])
    return probabilities, np.asarray(directions), np.asarray(decoders)


def best_singular_atoms(left, scales, right, noise, radius):
    costs = np.sqrt(radius ** 2 + np.diag(right.T @ noise @ right)) * scales
    probabilities = costs / costs.sum()
    decoder = left.T * (scales / probabilities)[:, None]
    return probabilities, right.T, decoder


def moment_program(contrast, noise, radius=0, cap=None):
    """Lower bound in the original coordinates, using all expected rank-one minors."""
    import cvxpy as cp

    n_leads, n_channels = contrast.shape
    n = n_leads * n_channels
    flattened = contrast.reshape(n)
    covariance = cp.Variable((n, n), symmetric=True)
    moment = covariance + np.outer(flattened, flattened)
    limit = cp.Variable(nonneg=True) if cap is None else cap
    conditions = [covariance >> 0, limit * np.eye(n) - covariance >> 0]
    for t, u in combinations(range(n_leads), 2):
        for i, j in combinations(range(n_channels), 2):
            conditions.append(moment[t*n_channels+i, u*n_channels+j] == moment[t*n_channels+j, u*n_channels+i])
    cost = cp.trace(np.kron(np.eye(n_leads), noise) @ moment)
    objective = cost + radius ** 2 * limit
    problem = cp.Problem(cp.Minimize(objective), conditions)
    problem.solve(solver="CLARABEL", tol_gap_abs=1e-9, tol_gap_rel=1e-9, tol_feas=1e-10)
    if problem.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
        raise RuntimeError(problem.status)
    return float(problem.value), problem.status


def instance(rng, shape, level):
    n_leads, n_channels = shape
    left = np.linalg.qr(rng.normal(size=(n_leads, 2)))[0]
    right = np.linalg.qr(rng.normal(size=(n_channels, 2)))[0]
    covariance_basis = np.linalg.qr(rng.normal(size=(n_channels, n_channels)))[0]
    scales = np.array([1, rng.uniform(0.12, 1)])
    covariance_spectrum = np.exp(rng.uniform(np.log(0.1), np.log(8), size=n_channels))
    if level == 0:
        covariance_spectrum[:] = 1
    return (left * scales) @ right.T, (covariance_basis * covariance_spectrum) @ covariance_basis.T


def total_checks():
    rng = np.random.default_rng(SEED)
    shapes = ((2, 2), (2, 3), (3, 4), (4, 5))
    radii = (0, 0.25, 0.75, 1.5, 3, 8)
    for index in range(48):
        shape = shapes[index % len(shapes)]
        radius = radii[(index // len(shapes) + index % len(shapes)) % len(radii)]
        yield index, *instance(rng, shape, index), radius


def exact_total_checks():
    for index, contrast, noise, radius in total_checks():
        left, scales, right, variances, basis = geometry(contrast, noise)
        t, n, mean_err = atom_moments(*physical_settings(contrast, noise, radius), contrast, noise)
        direct = t*radius**2+n
        expected = risk_formula(contrast, noise, radius)
        rho = float(np.prod(scales))
        np.testing.assert_allclose([direct, mean_err], [expected, 0.0], atol=7e-13, rtol=3e-13)
        ratio = np.sqrt((radius ** 2 + variances[1]) / (radius ** 2 + variances[0]))
        t2, n2, biased = atom_moments(*two_settings(left, scales, right, basis, ratio), contrast, noise)
        two_direct = t2*radius**2+n2
        two_value = risk_formula(contrast, noise, radius, settings=2)
        np.testing.assert_allclose([two_direct, biased], [two_value, 0], atol=7e-13, rtol=3e-13)
        weight = radius**2 + variances
        constrained = minimize_scalar(lambda x: rho*(weight[0]*np.exp(x)+weight[1]*np.exp(-x)),
                                      method="bounded", bounds=(-5, 5))
        np.testing.assert_allclose(base_noise(contrast, noise) + constrained.fun, two_value, rtol=2e-12)
        np.testing.assert_allclose(n - base_noise(contrast, noise),
                                   rho * (variances[0] * ratio_from_cap(t, rho)
                                          + variances[1] / ratio_from_cap(t, rho)), atol=7e-9)
        readouts = {
            "isotropic": preconditioned_settings(contrast, right, basis, np.ones(2)),
            "noise_only": physical_settings(contrast, noise, 0),
            "singular_atoms": best_singular_atoms(left, scales, right, noise, radius),
        }
        costs = {}
        for name, design in readouts.items():
            residual, variance, _ = atom_moments(*design, contrast, noise)
            costs[name] = residual * radius ** 2 + variance
        assert min(costs.values()) >= expected * (1 - 5e-13)
        coupling = np.linalg.norm((np.eye(contrast.shape[1]) - right @ right.T) @ noise @ right)
        yield {
            "index": index, "leads": contrast.shape[0], "channels": contrast.shape[1],
            "radius": radius, "off_plane_noise_coupling": float(coupling),
            "small_singular_value": scales[1], "small_noise_variance": variances[0],
            "large_noise_variance": variances[1], "optimal_residual": t, "optimal_noise": n,
            "formula": expected, "three_setting_risk": direct, "two_setting_risk": two_direct,
            "max_mean_discrepancy": max(mean_err, biased), **costs,
        }


def ratio_from_cap(cap, rho):
    relative = max(cap / rho, 1.0)
    return relative + np.sqrt((relative - 1) * (relative + 1))


def frontier_checks():
    rng = np.random.default_rng(SEED + 1)
    for i, shape in enumerate(((2, 2), (2, 3), (3, 4), (4, 5), (2, 4), (3, 3))):
        contrast, noise = instance(rng, shape, i)
        left, scales, right, variances, basis = geometry(contrast, noise)
        rho = float(np.prod(scales))
        limit = rho * variances.sum() / (2 * np.sqrt(np.prod(variances)))
        if i == 0:
            caps = rho*np.array([1, 1.01, 1.2, 1.5, 2, 4, 8, 16])
        else:
            caps = np.r_[np.linspace(rho, limit, 7), 1.4 * limit]
        for cap in caps:
            ratio = frontier_ratio(rho, variances, cap)
            t, n, mean_err = atom_moments(
                *preconditioned_settings(contrast, right, basis, np.array([1, ratio**2])), contrast, noise)
            t2, n2, mean_err2 = atom_moments(*two_settings(left, scales, right, basis, ratio), contrast, noise)
            expected = base_noise(contrast, noise) + rho * (variances[0]*ratio + variances[1]/ratio)
            np.testing.assert_allclose([n, n2, t2, mean_err, mean_err2], [expected, expected, 2*t, 0, 0],
                                       rtol=4e-13, atol=2e-12)
            assert t <= cap * (1 + 1e-13)
            yield i, contrast, noise, cap, expected


def write_csv(path, entries):
    with path.open("w", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=list(entries[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(entries)


def conic_checks(exact, frontier):
    rows = []
    for (i, contrast, noise, radius), result in zip(total_checks(), exact):
        numerical, status = moment_program(contrast, noise, radius=radius)
        rows.append({"kind": "total", "index": i, "radius_or_budget": radius, "analytic": result["formula"],
                     "moment_program": numerical, "status": status})
    for i, contrast, noise, cap, expected in frontier:
        numerical, status = moment_program(contrast, noise, cap=cap)
        rows.append({"kind": "frontier", "index": i, "radius_or_budget": cap, "analytic": expected,
                     "moment_program": numerical, "status": status})
    for row in rows:
        row["scaled_discrepancy"] = abs(row["moment_program"] - row["analytic"]) / max(1, row["analytic"])
        assert row["scaled_discrepancy"] < 3e-7, row
    write_csv(OUT / "directional_noise_conic.csv", rows)
    print(f"Moment programs: {len(rows)}. Maximum scaled discrepancy: "
          f"{max(row['scaled_discrepancy'] for row in rows):.3g}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--conic", action="store_true")
    args = parser.parse_args()
    results = list(exact_total_checks())
    frontier = list(frontier_checks())
    write_csv(OUT / "directional_noise_atoms.csv", results)
    active = [row for row in results if row["radius"] > 0]
    summary = {
        "total_risk_instances": len(results), "frontier_instances": len(frontier),
        "coupled_off_plane_cases": sum(row["off_plane_noise_coupling"] > 1e-10 for row in results),
        "max_unbiasedness_discrepancy": max(row["max_mean_discrepancy"] for row in results),
        "max_three_setting_price_reduction": max(1-row["three_setting_risk"]/row["two_setting_risk"] for row in active),
        "exact_two_setting_residual_ratio_at_equal_noise": 2,
    }
    (OUT / "directional_noise_checks.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    if args.conic:
        conic_checks(results, frontier)


if __name__ == "__main__":
    main()
