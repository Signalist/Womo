"""Replay the published five-outlet, fixed-throughput blockage measurements."""

import argparse
import csv
from hashlib import sha256
from io import BytesIO
from itertools import product
from pathlib import Path
import subprocess
from tempfile import NamedTemporaryFile

import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parent
ASSETS = ROOT.parents[1] / ".cache" / "hydraulic-manifold"
SOURCE = "https://mdpi-res.com/catalysts/catalysts-09-00308/article_deploy/html/images/"
FIGURES = {
    8: "dbf1e12c50fe443255c78f9d77b23adbd5fd268f59d3a9bf22b81feb01c9432a",
    9: "c785b732031b135d03045f809df6e0fa76ef2bda3332c52b6301fef42459a8b8",
    10: "670bcd623829f8c5960114fb4009f03d8c3022e45a2ba7bedf0782835b0eb1c4",
    11: "a6d15cf366e89b65c19e7db1d781aaf1b9ac2d7fb0d72f45c464f5cc9d237c65",
}
TOTAL = 2000 / 60  # cubic millimetres per second
NORMAL = 16.5  # kPa s / mm^3
BLOCKED = 165000  # convert MPa s / mm^3 to kPa s / mm^3

# Edge IDs follow Figure 8. Edge 1 is upstream of every reported gauge and its
# drop cancels at fixed total, so node "feed" is just downstream of edge 1.
CHANNELS = (
    (2, "feed", "near1", .01), (3, "feed", "near3", .01),
    (4, "near1", "near2", 7.34), (5, "near2", "near3", 7.34),
    (6, "near1", "mid1", .01), (7, "near2", "mid3", 39.44), (8, "near3", "mid5", .01),
    (9, "mid1", "mid2", .01), (10, "mid2", "mid3", .16),
    (11, "mid3", "mid4", .16), (12, "mid4", "mid5", .01),
    (13, "mid1", "far1", 25.15), (14, "mid2", "between2and3", .01),
    (15, "mid4", "between3and4", .01), (16, "mid5", "far5", 25.15),
    (17, "far1", "far2", 34.47), (18, "far2", "between2and3", 16.67),
    (19, "between2and3", "far3", .01), (20, "far3", "between3and4", .01),
    (21, "between3and4", "far4", 16.67), (22, "far4", "far5", 34.47),
    (23, "far1", "MR1", .01), (24, "far2", "MR2", .01), (25, "far3", "MR3", 20.40),
    (26, "far4", "MR4", .01), (27, "far5", "MR5", .01),
)
PRESSURE_BOXES = (
    (470, 560, 310, 403, (0, 0, 255)),
    (490, 585, 846, 943, (255, 0, 0)),
    (530, 613, 996, 1092, (0, 129, 0)),
    (711, 788, 1000, 1116, (255, 129, 0)),
    (1192, 1277, 1074, 1163, (129, 129, 255)),
)
FLOW_ROWS = ((201, 242), (483, 545), (760, 823), (1044, 1103))
PIXEL_TOL = 3


def source_figure(number):
    ASSETS.mkdir(parents=True, exist_ok=True)
    path = ASSETS / f"mdpi-graph-{number:03}.png"
    if path.exists():
        data = path.read_bytes()
    else:
        address = f"{SOURCE}catalysts-09-00308-g{number:03}.png"
        data = subprocess.run(
            ["curl", "--fail", "--silent", "--show-error", "--location", "--max-time", "7", address],
            capture_output=True, check=True,
        ).stdout
        assert sha256(data).hexdigest() == FIGURES[number], address
        with NamedTemporaryFile(dir=ASSETS, delete=False) as temp:
            temp.write(data)
        Path(temp.name).replace(path)
    assert sha256(data).hexdigest() == FIGURES[number], path
    with Image.open(BytesIO(data)) as figure:
        return np.array(figure.convert("RGB"))


def axis(x, pixels, values):
    def transform(point, left, right):
        return values[0] + (point-left) * (values[1]-values[0]) / (right-left)

    value = transform(x, *pixels)
    endpoints = [transform(x+a, pixels[0]+b, pixels[1]+c)
                 for a, b, c in product((-PIXEL_TOL, PIXEL_TOL), repeat=3)]
    return value, min(endpoints), max(endpoints)


def matching_pixels(rgb, x0, x1, y0, y1, color):
    row, col = np.where((rgb[y0:y1, x0:x1] == color).all(axis=2))
    return np.column_stack((col+x0, row+y0))


def pressure_markers(rgb):
    origin = np.array([290, 1336])
    for i, (x0, x1, y0, y1, color) in enumerate(PRESSURE_BOXES, 1):
        measured = matching_pixels(rgb, x0, x1, y0, y1, (0, 0, 0))
        assert 2700 < len(measured) < 3200
        assert np.all(np.abs(np.ptp(measured, axis=0) - 60) <= 3)
        # The nearly horizontal MR5 ray has a longer clean segment before its marker.
        ray_left, ray_right = (600, 1100) if i == 5 else (325, 455)
        reference = matching_pixels(rgb, ray_left, ray_right, 400, 1334, color) - origin
        angle = np.median(np.arctan2(reference[:, 1], reference[:, 0]))
        radial_normal = np.array([-np.sin(angle), np.cos(angle)])
        colored = matching_pixels(rgb, x0, x1, y0, y1, color) - origin
        arc = colored[np.abs(colored @ radial_normal) > 6].astype(float)
        # Remove the outgoing straight ray and find the center from the exposed arc.
        offset = arc.mean(axis=0)
        arc -= offset
        quadratic = np.sum(arc**2, axis=1)
        fitted, *_ = np.linalg.lstsq(np.column_stack((2*arc, np.ones(len(arc)))), quadratic, rcond=None)
        center = fitted[:2]
        radius = np.sqrt(np.dot(center, center) + fitted[2])
        assert 23 < radius < 30
        assert np.max(np.abs(np.linalg.norm(arc-center, axis=1) - radius)) < 4
        yield measured.mean(axis=0), center + origin + offset


def reconstruct():
    nodes = sorted({name for _, a, b, _ in CHANNELS for name in (a, b)})
    supply = np.zeros(len(nodes))
    supply[nodes.index("feed")] = TOTAL
    reactor = [nodes.index(f"MR{i}") for i in range(1, 6)]
    manifold = np.zeros((len(nodes), len(nodes)))
    assert [i for i, *_ in CHANNELS] == list(range(2, 28))
    for _, a, b, resistance in CHANNELS:
        edge = np.eye(len(nodes))[nodes.index(a)] - np.eye(len(nodes))[nodes.index(b)]
        manifold += np.outer(edge, edge) / resistance

    system = manifold.copy()
    system[reactor, reactor] += 1 / NORMAL
    nominal = np.linalg.solve(system, supply)
    np.testing.assert_allclose(nominal[reactor], nominal[reactor][::-1], rtol=1e-10)
    nominal_q = nominal[reactor] / NORMAL
    np.testing.assert_allclose(nominal_q.sum(), TOTAL, rtol=1e-10)
    np.testing.assert_allclose(system @ nominal, supply, rtol=0, atol=1e-9)
    assert np.all(nominal > 0)

    measured_ports = [reactor[0], reactor[-1]]
    reference, connected, parallel, q_changes = [], [], [], None
    parallel_resistance = nominal[nodes.index("feed")] / nominal_q
    for target, index in enumerate(reactor):
        computed = []
        for target_g in (1 / BLOCKED, 0.0):
            change = target_g - 1 / NORMAL
            new_system = system.copy()
            new_system[index, index] += change
            solved = np.linalg.solve(new_system, supply)
            transfer = np.linalg.solve(system, np.eye(len(nodes))[index])
            predicted = nominal - change * nominal[index] / (1 + change * transfer[index]) * transfer
            np.testing.assert_allclose(solved, predicted, rtol=2e-10, atol=2e-9)
            branch_q = solved[reactor] / NORMAL
            branch_q[target] = solved[index] * target_g
            np.testing.assert_allclose(branch_q.sum(), TOTAL, rtol=1e-10)
            np.testing.assert_allclose(new_system @ solved, supply, rtol=0, atol=1e-9)
            computed.append((solved - nominal)[measured_ports])
        reference.append(computed[0])
        connected.append(computed[1])

        parallel_g = 1 / parallel_resistance
        parallel_g[target] = 0
        new_feed = TOTAL / parallel_g.sum()
        parallel_q = new_feed * parallel_g
        parallel_pressure = NORMAL * parallel_q
        parallel_pressure[target] = new_feed
        parallel.append((parallel_pressure - nominal[reactor])[[0, -1]])
        if target == 4:
            q_changes = 100 * (np.array([branch_q[:4], parallel_q[:4]]) / nominal_q[:4] - 1)
    return np.array(reference), np.array(connected), np.array(parallel), q_changes


def save(path, header, rows):
    with path.open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(header.split())
        for row in rows:
            writer.writerow(f"{v:.9f}" if isinstance(v, (float, np.floating)) else v for v in row)


def absolute_error(prediction, ranges):
    center, low, high = ranges.T
    return np.array((abs(prediction-center), np.maximum(np.maximum(low-prediction, prediction-high), 0),
                     np.maximum(abs(prediction-low), abs(prediction-high))))


def run(output):
    source_figure(8)
    source_figure(9)
    rgb = source_figure(10)
    physical, published, pixels = [], [], []
    for index, (closed, open_) in enumerate(pressure_markers(rgb), 1):
        physical.append([axis(closed[0], (290, 1520), (0, 200)), axis(closed[1], (1336, 103), (0, 200))])
        published.append([axis(open_[0], (290, 1520), (0, 200)), axis(open_[1], (1336, 103), (0, 200))])
        pixels += [(10, index, "measured", *closed), (10, index, "model", *open_)]
    design, connected, parallel, q_changes = reconstruct()
    physical, published = map(np.array, (physical, published))
    mapping = min(([0, 1], [1, 0]), key=lambda p: ((design[:, p] - published[..., 0])**2).sum())
    save(output / "reactor-blockage-pressure.csv",
         "blocked_reactor port measured_kpa measured_lo measured_hi plotted_model_kpa plotted_model_lo "
         "plotted_model_hi reconstructed_design_kpa connected_closure_kpa independent_closure_kpa",
         [(i+1, name, *physical[i, j], *published[i, j],
           design[i, origin], connected[i, origin], parallel[i, origin])
          for i in range(5) for j, (name, origin) in enumerate(zip("AB", mapping, strict=True))])

    rgb = source_figure(11)
    flow = []
    for i, (y0, y1) in enumerate(FLOW_ROWS, 1):
        orange = matching_pixels(rgb, 510, 1400, y0, y1, (255, 126, 37))
        right_edges = [orange[orange[:, 1] == row, 0].max() for row in range(y0, y1)]
        assert len(set(right_edges)) == 1
        right_edge = right_edges[0] + 0.5
        flow.append(axis(right_edge, (312.0, 1574.5), (-10, 50)))
        pixels.append((11, i, "flow_change", right_edge, (y0+y1)/2))
    flow = np.array(flow)
    save(output / "reactor-blockage-flow.csv",
         "unblocked_reactor measured_change_pp measured_lo measured_hi connected_closure_pp independent_closure_pp",
         [(i+1, *flow[i], *q_changes[:, i]) for i in range(4)])
    save(output / "reactor-blockage-pixels.csv", "figure reactor series x y", pixels)

    metrics = []
    physical = physical.reshape(-1, 3)
    plotted_center, plotted_lo, plotted_hi = published.reshape(-1, 3).T
    measured_center, measured_lo, measured_hi = physical.T
    plotted_error = np.array((abs(plotted_center-measured_center),
                              np.maximum(np.maximum(plotted_lo-measured_hi, measured_lo-plotted_hi), 0),
                              np.maximum(abs(plotted_lo-measured_hi), abs(plotted_hi-measured_lo))))
    assert np.all(measured_lo > 0)
    metrics.append(("pressure_kpa", "published", len(physical), *plotted_error.mean(axis=1),
                    int((plotted_center > 0).sum())))
    for model, prediction in (("connected", connected[:, mapping]), ("independent", parallel[:, mapping])):
        prediction = prediction.ravel()
        error = absolute_error(prediction, physical)
        metrics.append(("pressure_kpa", model, len(prediction), *error.mean(axis=1), int((prediction > 0).sum())))
    for model, prediction in zip(("connected", "independent"), q_changes, strict=True):
        error = absolute_error(prediction, flow)
        metrics.append(("flow_change_pp", model, len(prediction), *error.mean(axis=1), int((prediction > 0).sum())))
    save(output / "reactor-blockage-summary.csv", "outcome model values mae mean_abs_lo mean_abs_hi positive_predictions",
         metrics)
    least_discrepancy = max(flow[:, 1].max() - flow[:, 2].min(), 0) / 2
    # The zero-sum contrast diagnoses a common pressure-reference effect
    # without recalibrating either prediction to the physical observations.
    pair = physical.reshape(5, 2, 3)
    pair_centers, pair_low, pair_high = pair.transpose(2, 0, 1)
    contrast = np.column_stack((pair_centers[:, 0] - pair_centers[:, 1],
                                pair_low[:, 0] - pair_high[:, 1], pair_high[:, 0] - pair_low[:, 1]))
    connected_ab = connected[:, mapping]
    residual_lo = pair_low - connected_ab
    residual_hi = pair_high - connected_ab
    contrast_rows = []
    for i, limits in enumerate(contrast):
        a, b = connected_ab[i]
        lower, upper = residual_lo[i].max(), residual_hi[i].min()
        contrast_rows.append((i+1, *limits, a-b, lower, upper, max(lower-upper, 0)/2))
    save(output / "reactor-blockage-contrast.csv", "blocked_reactor measured_kpa measured_lo measured_hi "
         "predicted_kpa shared_shift_lower shared_shift_upper least_max_postshift_error_kpa", contrast_rows)
    shared_floor = max(residual_lo.max() - residual_hi.min(), 0) / 2
    print(f"Minimum maximum flow discrepancy of a common multiplier: {least_discrepancy:.4f} pp")
    print(f"Minimum maximum pressure discrepancy after a global offset: {shared_floor:.4f} kPa")
    print(f"Pressure plot's A/B map to MR{(1, 5)[mapping[0]]}/MR{(1, 5)[mapping[1]]}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT)
    run(parser.parse_args().output)
