"""Fixed-budget correction yield from a ranked prefix and a uniform reserve."""
import json
from math import ceil, log, sqrt
from pathlib import Path

import numpy as np

from native_paid_bounds import ERR_TOL, archive_windows
from native_realized_certificate import upper_total
from native_swap_audit import CONFIG, DOMAINS, field_scores, velocity

ALPHA = .05 / 3
RESULT = Path("results/icml/ranked_reserve.json")


def reserve_size(n, budget):
    reserve = np.arange(1, budget + 1)
    g = .5 + sqrt(log(1 / ALPHA) / 2)
    bound = reserve + (n - budget + reserve) * g / np.sqrt(reserve)
    return int(reserve[np.argmin(bound)])


def evaluate(scores, losses, index, prefix, full):
    budget = len(scores) // 4
    n = 4 * budget
    priority = np.argsort(scores[:n], kind="stable")
    losses = losses[:n]
    errors = losses > ERR_TOL
    permutation = np.random.default_rng(381942 + index).permutation(n)
    rank = np.empty(n, dtype=int)
    rank[priority] = np.arange(n)
    random_ranks = rank[permutation]
    direct = priority[:budget]
    proposed = int(errors[direct].sum())
    oracle = min(budget, int(errors.sum()))
    policies = {}

    def record(name, paid, upper, s, hits):
        assert len(paid) == len(np.unique(paid)) == budget
        corrected = int(errors[paid].sum())
        denom = min(budget, sum(upper))
        policies[name] = dict(reserve=s, hits=hits, upper=upper, corrected=corrected,
                              certificate=corrected / denom if denom else 1.,
                              oracle_fraction=corrected / oracle if oracle else 1.,
                              retention=corrected / proposed if proposed else None,
                              residual_excess_mse=float((losses.sum() - losses[paid].sum()) / n))

    for size_name, s in (("fixed", ceil(.08 * budget)), ("derived", reserve_size(n, budget))):
        core = priority[:budget-s]
        tail = permutation[random_ranks >= len(core)][:s]
        h, x = (int(errors[ids].sum()) for ids in (core, tail))
        upper = upper_total(n-len(core), s, x, tail=ALPHA)
        record("prefix_" + size_name, np.r_[core, tail], [h, upper], s, [h, x])

        inside = permutation[random_ranks < budget][:budget-s]
        outside = permutation[random_ranks >= budget][:s]
        h, x = (int(errors[ids].sum()) for ids in (inside, outside))
        upper = [upper_total(budget, budget-s, h, tail=ALPHA/2),
                 upper_total(n-budget, s, x, tail=ALPHA/2)]
        record("exchange_" + size_name, np.r_[inside, outside], upper, s, [h, x])

    record("direct", direct, [budget], 0, [proposed])
    primary = policies["prefix_derived"]
    return dict(windows=n, trimmed=len(scores)-n, budget=budget, read_sites=n*prefix+budget*(full-prefix),
                full_sites=n*full, oracle=oracle, direct=proposed, policies=policies,
                passes=bool(primary["certificate"] >= .5 and primary["corrected"] >= .9*proposed),
                improves_five_points=bool(primary["certificate"] >= policies["exchange_fixed"]["certificate"]+.05))


def run():
    records = json.loads((CONFIG / "ranked_weather.json").read_text())
    fields = json.loads((CONFIG / "ranked_fields.json").read_text())
    metadata, scores, losses = archive_windows(records, 2023)
    result = {"weather": dict(**evaluate(scores, losses, 0, 4, 6),
                              eligible_stations=sum(bool(x.get("windows")) for x in metadata))}
    for index, domain in enumerate(DOMAINS[1:], 1):
        rows = [row for row in fields if row["dataset"] == domain]
        assert len(rows) == 4
        scores, losses = (np.concatenate(v) for v in zip(*(field_scores(velocity(row)) for row in rows)))
        result[domain] = evaluate(scores, losses, index, 4, 64)
    RESULT.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    run()
