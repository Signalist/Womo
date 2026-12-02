"""Retrospective single-profile comparator with every calibration setting retained."""

import argparse
import csv
from pathlib import Path

import numpy as np

from spe10_commission import M, PLATES, TEST, TRAIN, choose, fields, network, table
from saigup_inlet import ROOT
from saigup_layout_transfer import DOUBLE, PRIMARY, SINGLE, LocalScore, flow, write_rows
from saigup_meter_error import PairEnvelope, worst_report


def evaluate(archive, out):
    raw = fields(archive)
    with (ROOT / "spe10-commission-pressure.csv").open() as f:
        labels = {
            (int(row["layer"]), row["banks"], int(row["inlet"])): int(row["truth"])
            for row in csv.DictReader(f)
            if row["rule"] == "zero"
        }
    rows = []
    for plate in PLATES:
        layouts = []
        for banks in TRAIN:
            net = network(raw, plate, banks)
            p, q = flow(net)
            score = LocalScore(q, p / net[-1], PRIMARY)
            layouts.append(choose(table(score, range(M - 1)), 1, (SINGLE, DOUBLE)))
        for banks in TEST:
            net = network(raw, plate, banks)
            p, q = flow(net)
            bank_id = "-".join(map(str, banks))
            truth = np.array([labels[plate[0], bank_id, i] for i in range(M - 1)])
            cached = {}
            for pilot, groups in zip(TRAIN, layouts, strict=True):
                if groups not in cached:
                    values = np.asarray([sum(q[list(g)]) for g in groups])
                    robust, hit, _ = worst_report(
                        values,
                        PairEnvelope(M, groups),
                        (p, net[-1], p + 2 * net[-1] / M**2),
                        "relative",
                        PRIMARY,
                    )
                    assert np.all((robust == 0) | (robust == truth))
                    cached[groups] = (np.count_nonzero(robust), hit)
                guaranteed, hit = cached[groups]
                rows.append(
                    (
                        plate[0],
                        "-".join(map(str, pilot)),
                        bank_id,
                        len(groups),
                        guaranteed,
                        hit,
                        "|".join(",".join(map(str, g)) for g in groups),
                    )
                )
    write_rows(out, "layer pilot banks reports robust witnessed meters", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "spe10-single-setting.csv")
    args = parser.parse_args()
    evaluate(args.archive, args.output)
