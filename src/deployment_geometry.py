"""Check the sharp variance interval and the value lost by score aggregation."""

import json
from pathlib import Path

import numpy as np


OUT = Path("results/icml/deployment_geometry.json")


def envelope(alpha, theta):
    return (np.cos(min(np.pi / 2, alpha + theta)) ** 2,
            np.cos(max(0.0, alpha - theta)) ** 2)


def extreme_subspace(alpha, theta, maximize):
    b = np.array([np.cos(theta), np.sin(theta), 0])
    perpendicular = np.array([b[1], -b[0], 0])
    normal = np.array([0, 0, 1])
    if maximize and alpha < theta:
        c = np.sqrt(max(0.0, np.cos(alpha) ** 2 - b[0] ** 2)) / b[1]
        v = c * perpendicular + np.sqrt(max(0.0, 1 - c * c)) * normal
        return np.column_stack([b, v])
    if not maximize and alpha + theta > np.pi / 2:
        c = np.cos(alpha) / b[1]
        v = c * perpendicular + np.sqrt(max(0.0, 1 - c * c)) * normal
        return v[:, None]
    return np.array([[np.cos(alpha)], [np.sin(alpha) * (1 if maximize else -1)], [0]])


def main():
    half_pi = np.pi / 2
    worst = 0.0
    angles = np.linspace(0, half_pi, 61)
    for alpha in angles:
        for theta in angles:
            a = np.array([1, 0, 0])
            b = np.array([np.cos(theta), np.sin(theta), 0])
            for maximize, target in zip((False, True), envelope(alpha, theta)):
                q = extreme_subspace(alpha, theta, maximize)
                worst = max(worst, abs(np.linalg.norm(q.T @ a) ** 2 - np.cos(alpha) ** 2),
                            abs(np.linalg.norm(q.T @ b) ** 2 - target))

    rng = np.random.default_rng(3811)
    violation = 0.0
    summary_discrepancy = 0.0
    for _ in range(16_000):
        d = rng.integers(3, 19)
        r = rng.integers(1, d)
        M = rng.normal(size=(r, d))
        q, _ = np.linalg.qr(M.T)
        a, b = rng.normal(size=(2, d))
        a /= np.linalg.norm(a)
        b /= np.linalg.norm(b)
        p_a, p_b = a @ q, b @ q
        quotient = np.linalg.norm(p_a).clip(0, 1)
        lo, hi = envelope(np.arccos(quotient), np.arccos(abs(a @ b).clip(0, 1)))
        v = np.linalg.norm(p_b) ** 2
        violation = max(violation, lo - v, v - hi)

        score_summary = q @ p_a
        explained_via_covariance = np.linalg.norm(
            np.linalg.lstsq(score_summary[:, None], b, rcond=None)[0] * score_summary
        ) ** 2
        explained_via_angle = (p_a @ p_b) ** 2 / (p_a @ p_a)
        summary_discrepancy = max(summary_discrepancy, abs(explained_via_covariance - explained_via_angle))

    results = {
        "sharp_endpoint_cases": 2 * len(angles) ** 2,
        "max_constructed_attainment_error": worst,
        "random_subspaces": 16_000,
        "max_envelope_violation": violation,
        "max_summary_projection_discrepancy": summary_discrepancy,
    }
    assert max(worst, violation, summary_discrepancy) < 1e-13, results
    OUT.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
