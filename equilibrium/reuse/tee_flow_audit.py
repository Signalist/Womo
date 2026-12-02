"""Recover matched flow and head-loss intervals from an open two-valve tee experiment."""

import argparse
from fractions import Fraction as F
from hashlib import sha256
from itertools import combinations, product
from pathlib import Path
from subprocess import check_output, run
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from saigup_inlet import ROOT
from saigup_layout_transfer import write_rows


URL = "https://irrigate.whu.edu.cn/jsgg/CN/PDF/10.12396/jsgg.2025264"
DIGEST = "938a7b053322e2c83de0d78e4c3bedbec45d386ffcdc3f058fa3706be1512688"
CACHE = ROOT.parents[1] / ".cache" / "tee-2025264" / "paper.pdf"
OPENINGS = (30, 45, 60, 75, 90)
RGB = ((62, 117, 196), (250, 174, 22), (152, 158, 161), (242, 106, 42), (83, 155, 214))
NEAR_CURVE = {
    ("straight", 90, 90),
    ("branch", 60, 90),
    ("branch", 60, 75),
    ("branch", 45, 90),
    ("branch", 90, 75),
    ("branch", 60, 75),
}


def source(path):
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        body = check_output(
            [
                "curl",
                "--fail",
                "--silent",
                "--show-error",
                "--location",
                "--max-time",
                "20",
                "--max-filesize",
                "3000000",
                URL,
            ]
        )
        assert sha256(body).hexdigest() == DIGEST
        path.write_bytes(body)
    assert sha256(path.read_bytes()).hexdigest() == DIGEST


def interval(ys, bottom, top, low, high):
    points = [
        low + (high - low) * F(b - mark, b - a)
        for b, a, mark in product((bottom - 2, bottom + 2), (top - 2, top + 2), ys)
    ]
    return min(points), max(points)


def extract(path, cache):
    source(path)
    run(["pdfimages", "-png", str(path), str(cache / "fig")], check=True)
    files = [cache / "fig-001.png", cache / "fig-004.png"]
    q, h = [np.asarray(Image.open(f).convert("RGB"), dtype=int) for f in files]
    assert q.shape == (472, 921, 3) and h.shape == (488, 1004, 3)
    # Independent visual center reads in original image coordinates, rows in
    # increasing straight-valve angle and columns in increasing branch angle.
    centers = {
        "flow": (
            (350, 338, 288, 236, 211),
            (300, 275, 228, 184, 132),
            (236, 230, 206, 159, 122),
            (211, 197, 160, 126, 93),
            (170, 95, 78, 63, 48),
        ),
        "straight": (
            (277, 263, 229, 203, 176),
            (232, 269, 265, 252, 225),
            (190, 243, 274, 273, 262),
            (165, 209, 236, 242, 272),
            (132, 194, 242, 258, 272),
        ),
        "branch": (
            (272, 205, 172, 114, 96),
            (309, 265, 243, 186, 156),
            (321, 297, 295, 237, 198),
            (342, 324, 303, 295, 284),
            (334, 326, 301, 298, 296),
        ),
    }
    bins = {
        "flow": (q, (137, 287, 437, 588, 737), 403, 17, F(12), F(15)),
        "straight": (h, (82, 185, 288, 391, 494), 367, 67, F(11, 10), F(3, 2)),
        "branch": (h, (581, 681, 782, 883, 984), 367, 70, F(3, 2), F(5, 2)),
    }
    checks, values = [], {}
    for kind, (image, xs, bot, top, low, hi) in bins.items():
        for i, j in product(range(5), repeat=2):
            x, y = xs[j], centers[kind][i][j]
            straight, branch = OPENINGS[i], OPENINGS[j]
            color = RGB[i if kind == "flow" else (4, 1, 2, 3, 0)[i]]
            # JPEG pixels vary near markers, so check for the curve's hue
            # at the center or directly beside a marker hidden by a crossing.
            box = image[y - 6 : y + 7, x - 5 : x + 6]
            squared = ((box - np.array(color)) ** 2).sum(axis=2)
            dy, dx = np.unravel_index(np.argmin(squared), squared.shape)
            match = int(squared[dy, dx])
            dy, dx = int(dy) - 6, int(dx) - 5
            visible = True
            if match > 2100 or abs(dy) > 5:
                wide = image[y - 10 : y + 11, x - 13 : x + 14]
                squared = ((wide - np.array(color)) ** 2).sum(axis=2)
                dy, dx = np.unravel_index(np.argmin(squared), squared.shape)
                match, dy, dx = int(squared[dy, dx]), int(dy) - 10, int(dx) - 13
                visible = (kind, straight, branch) in NEAR_CURVE and match < 2700
            if visible:
                marks = (y - 3, y + 3)
            else:
                # The author describes the branch coefficient as increasing
                # with branch opening. Bracket one occluded crossing by its
                # visible neighbors instead of assigning it a point value.
                assert (kind, straight, branch) == ("branch", 90, 60)
                marks = (centers[kind][i][j + 1] - 3, centers[kind][i][j - 1] + 3)
            limits = interval(marks, bot, top, low, hi)
            values[straight, branch, kind] = limits
            checks.append(
                (
                    kind,
                    straight,
                    branch,
                    x,
                    y,
                    bot,
                    top,
                    low,
                    hi,
                    dx,
                    dy,
                    match,
                    int(visible),
                    *map(float, limits),
                )
            )
    return values, checks


def head_losses(values):
    velocity_per_flow = 1 / (3600 * np.pi * 0.06**2 / 4)
    by_state, rows = {}, []
    for s, b in product(OPENINGS, repeat=2):
        q = values[s, b, "flow"]
        vhi = float(q[1]) * velocity_per_flow
        energy = [(float(x) * velocity_per_flow) ** 2 / (2 * 9.81) for x in q]
        components = [
            tuple(float(values[s, b, kind][i]) * energy[i] for i in (0, 1))
            for kind in ("straight", "branch")
        ]
        assert components[0][1] < components[1][0]
        head = components[1]
        allowance = 500 / (1000 * 9.81) + (1.01**2 - 1) * (1 + (1.01 / 0.99) ** 2) * vhi**2 / (2 * 9.81)
        full = (head[0] - allowance, head[1] + allowance)
        by_state[s, b] = (q, head, full)
        rows.append((s, b, *map(float, q), *components[0], *head, *full, allowance))
    return by_state, rows


def overlap(a, b, radius, all_centers):
    lo, hi = (1, 0) if all_centers else (0, 1)
    return max(a[lo], b[lo]) * (1 - radius), min(a[hi], b[hi]) * (1 + radius)


def evaluate(by_state):
    rows, summary = [], []
    for radius in (F(0), F(1, 200), F(1, 100), F(1, 50)):
        for all_centers in (False, True):
            found = []
            for i, j in combinations(by_state, 2):
                qi, hi, fi = by_state[i]
                qj, hj, fj = by_state[j]
                a, b = overlap(qi, qj, radius, all_centers)
                if a > b:
                    continue
                fig = max(hj[0] - hi[1], hi[0] - hj[1])
                independent = max(fj[0] - fi[1], fi[0] - fj[1])
                found.append((fig, independent, i, j))
                rows.append(
                    (
                        float(radius),
                        int(all_centers),
                        *i,
                        *j,
                        float(a),
                        float(b),
                        *hi,
                        *hj,
                        fig,
                        independent,
                    )
                )
            best = max(found) if found else (0, 0, ("", ""), ("", ""))
            summary.append(
                (
                    float(radius),
                    int(all_centers),
                    len(found),
                    sum(x[0] > 0 for x in found),
                    sum(x[1] > 0 for x in found),
                    best[0],
                    *best[2],
                    *best[3],
                    max(0, best[0] / 2),
                )
            )
    return rows, summary


def conditional_pairs(pairs, values):
    """Post hoc checks when an opening or a coefficient-range cap is public."""
    rows = []
    conditions = (
        ("same-straight-opening", lambda a, b: a[0] == b[0]),
        ("same-branch-opening", lambda a, b: a[1] == b[1]),
        ("same-opening-ratio", lambda a, b: a[0] * b[1] == b[0] * a[1]),
        (
            "coefficients-below-2.2",
            lambda a, b: max(values[a + ("branch",)][1], values[b + ("branch",)][1]) <= F(11, 5),
        ),
    )
    for name, applies in conditions:
        hits = [
            (x[-2], tuple(x[2:4]), tuple(x[4:6]))
            for x in pairs
            if x[:2] == (0.01, 1) and applies(tuple(x[2:4]), tuple(x[4:6]))
        ]
        best = max(hits, default=(0, ("", ""), ("", "")))
        rows.append((name, len(hits), sum(x[0] > 0 for x in hits), best[0], *best[1], *best[2]))
    return rows


def main(archive, out):
    with TemporaryDirectory(dir=ROOT.parents[1] / ".tmp") as workspace:
        values, checks = extract(archive, Path(workspace))
    by_state, heads = head_losses(values)
    pairs, summary = evaluate(by_state)
    write_rows(
        out / "tee-flow-pixels.csv",
        "plot straight branch x y bottom_y top_y bottom_value top_value hue_dx hue_dy hue_squared visible value_low value_high",
        checks,
    )
    write_rows(
        out / "tee-flow-heads.csv",
        "straight branch q_low q_high straight_head_low straight_head_high max_head_low max_head_high independent_low independent_high independent_halfwidth",
        heads,
    )
    write_rows(
        out / "tee-flow-pairs.csv",
        "radius all_center_choices straight_a branch_a straight_b branch_b shared_q_low shared_q_high head_a_low head_a_high head_b_low head_b_high figure_gap independent_gap",
        pairs,
    )
    write_rows(
        out / "tee-flow-summary.csv",
        "radius all_center_choices shared_flow_pairs separating_figure separating_independent widest_figure_gap straight_a branch_a straight_b branch_b symmetric_head_halfwidth",
        summary,
    )

    write_rows(
        out / "tee-flow-conditional.csv",
        "filter shared_flow_pairs separating_figure widest_figure_gap straight_a branch_a straight_b branch_b",
        conditional_pairs(pairs, values),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=CACHE)
    parser.add_argument("--output", type=Path, default=ROOT)
    args = parser.parse_args()
    main(args.archive, args.output)
