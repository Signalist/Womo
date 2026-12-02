"""Price frozen meter layouts over different deployment horizons."""

import argparse
from collections import defaultdict
import csv
from dataclasses import dataclass, field
from fractions import Fraction as F
from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from saigup_inlet import ROOT
from saigup_layout_transfer import write_rows


FAMILIES = {"spe10": "SPE10", "herten": "Herten", "descalvado": "Descalvado"}


@dataclass
class Bill:
    commissioning: dict = field(default_factory=dict)
    reports: int = 0
    fallbacks: int = 0

    def online(self, price):
        return self.reports + price * self.fallbacks

    def total(self, price, cycles):
        return sum(self.commissioning.values()) + cycles * self.online(price)


def load(source, family):
    bills = defaultdict(Bill)
    seen = set()
    with (source / f"targeted-split-{family}-grades.csv").open() as stream:
        for row in csv.DictReader(stream):
            layer, bank, rule = row["layer"], row["banks"], row["rule"]
            key = layer, bank, rule
            assert key not in seen
            seen.add(key)
            bill = bills[rule]
            setup = int(row["setup"])
            assert bill.commissioning.setdefault(layer, setup) == setup
            bill.reports += int(row["meters"])
            known = int(row["guaranteed"])
            assert known == int(row["witnessed"]) and 0 <= known <= 23
            bill.fallbacks += 23 - known
    assert len(seen) == len(bills) * 32 * len(bills["zero"].commissioning)
    return bills


def frontier(bills, fallback_price):
    """Exact winning rules over positive integer deployment lengths."""
    starts = {1}
    for a, b in combinations(bills.values(), 2):
        slope = a.online(fallback_price) - b.online(fallback_price)
        if slope:
            cross = F(sum(b.commissioning.values()) - sum(a.commissioning.values()), slope)
            floor = cross.numerator // cross.denominator
            starts.update(c for c in (floor, floor + 1) if c > 1)
    rows = []
    for start in sorted(starts):
        low = min(b.total(fallback_price, start) for b in bills.values())
        best = "|".join(sorted(k for k, b in bills.items() if b.total(fallback_price, start) == low))
        if not rows or rows[-1][1] != best:
            rows.append((start, best))
    return [
        (start, rows[i + 1][0] - 1 if i + 1 < len(rows) else "", best)
        for i, (start, best) in enumerate(rows)
    ]


def figure(costs, output):
    plt.rcParams.update(
        {
            "font.size": 8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "axes.axisbelow": True,
        }
    )
    fig, axes = plt.subplots(1, 3, figsize=(7.03, 2.04), sharex=True, layout="constrained")
    prices = F(3, 2)
    cycles = np.geomspace(1, 1024, 300)
    styles = (
        ("zero", "No flow reports", "#73777E", ":"),
        ("dense", "Full survey", "#B3592E", "--"),
        ("targeted", "Targeted reads", "#246089", "-"),
    )
    for ax, (family, bills) in zip(axes, costs.items(), strict=True):
        base = bills["pilot"]
        op = base.online(prices)
        for name, label, color, style in styles:
            bill = bills[name]
            intercept = sum(bill.commissioning.values()) - sum(base.commissioning.values())
            slope = float(bill.online(prices) - op)
            ax.semilogx(
                cycles,
                100 * (intercept / cycles + slope) / float(op),
                label=label,
                color=color,
                linestyle=style,
                linewidth=1.5,
            )
        ax.axhline(0, color="#272C35", linewidth=0.8, label="One complete calibration")
        ax.set_ylim(-14, 72)
        ax.set_xlim(1, 1024)
        ax.set_xticks([1, 5, 20, 100, 500], [1, 5, 20, 100, 500])
        ax.minorticks_off()
        ax.set_title(FAMILIES[family], loc="left", y=0.97)
        ax.grid(axis="y", color="#E0E4EA", linewidth=0.5)
        bands = frontier(bills, prices)
        for start, _, best in bands:
            if start > 1 and best == "targeted":
                ax.axvline(start, color="#246089", linewidth=0.6, alpha=0.65)
                ax.text(start, 3, f" {start}", color="#246089", fontsize=7)
    axes[0].set_ylabel("Cost difference per cycle\n(% of pilot online cost)")
    axes[1].set_xlabel("Deployment cycles")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncols=4, loc="outside lower center", frameon=False, fontsize=7)
    fig.savefig(output, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def run(source, out):
    all_bills = {family: load(source, family) for family in FAMILIES}
    rows, pieces = [], []
    for family, bills in all_bills.items():
        for name, bill in sorted(bills.items()):
            rows.append((family, name, sum(bill.commissioning.values()), bill.reports, bill.fallbacks))
        for price in map(F, ("1/2", "1", "3/2", "2", "3")):
            for lo, hi, winners in frontier(bills, price):
                pieces.append((family, str(price), lo, hi, winners))
    write_rows(
        out / "commission-bills.csv",
        "family rule commissioning reports_per_cycle fallbacks_per_cycle",
        rows,
    )
    write_rows(
        out / "commission-frontier.csv", "family fallback_price min_cycles max_cycles rules", pieces
    )
    figure(all_bills, out / "commission-frontier.pdf")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, default=ROOT)
    args = parser.parse_args()
    run(args.source, args.output)
