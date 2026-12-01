"""Check the continuous read-regret formulas against original Darcy footprints."""
from fractions import Fraction as F

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

from regional_parallel_switch import COLUMNS


PLATEAU = F(1, 3)
CLASSES = {"all affine": (True, True), "local only": (False, True),
           "remote only": (True, False), "unrestricted": (False, False)}


def pressure(hit, beta):
    return 1 / (1 - beta * hit)


def remote_regret_bracket(q, beta):
    r = 1 - q
    excess = r - PLATEAU
    lower, upper = F(0), 3 * excess
    for _ in range(50):
        k = (lower + upper) / 2
        left = pressure(r - k / 3, beta) - pressure(PLATEAU, beta)
        right = pressure(r + k * (q - r), beta) - pressure(r, beta)
        if left > right:
            lower = k
        else:
            upper = k
    assert 0 < lower < upper < 3 * excess
    low_loss = pressure(r + lower * (q - r), beta) - pressure(r, beta)
    high_loss = pressure(r - lower / 3, beta) - pressure(PLATEAU, beta)
    assert 0 < high_loss - low_loss < F(1, 10**13)
    return lower, low_loss, high_loss


def footprint_coefficients(read):
    """Build the load incidence directly from the seven geometric footprints."""
    masks = np.array([[col in (start, start + 1) for col in COLUMNS]
                      for start in range(-1, max(COLUMNS) + 1)], dtype=float)
    first, second = (index for index in range(3) if index != read)
    return masks[:, read], masks[:, first], masks[:, second], masks[:, 3], masks[:, 4]


def independent_optima(q, read, replies):
    observed, first, second, left, right = footprint_coefficients(read)
    base = replies[:, None] * observed + (q - replies[:, None]) * second + (1 - q) * right
    local, remote = first - second, left - right
    peak_lp = np.column_stack((local, remote, -np.ones_like(local)))
    peaks = []
    for t, offset in zip(replies, base, strict=True):
        result = linprog([0, 0, 1], A_ub=peak_lp, b_ub=-offset,
                         bounds=[(0, q - t), (0, 1 - q), (0, 1)])
        assert result.success, result.message
        peaks.append(result.fun)
    return base, local, remote, np.array(peaks)


def grid_feasible(q, beta, loss, replies, data, affine):
    base, local, remote, optima = data
    row, col, value = [], [], []
    caps = (1 - 1 / (1 / (1 - beta * optima) + loss)) / beta
    bounds = np.concatenate([caps[:, None] - base, np.zeros((len(replies), 2))], axis=1)
    row_width = len(local) + 2
    for i, t in enumerate(replies):
        row_start = i * row_width
        for j, (left, right) in enumerate(zip(local, remote, strict=True)):
            row.extend((row_start + j, row_start + j))
            col.extend((2 * i, 2 * i + 1))
            value.extend((left, right))
        for j in range(2):
            # Add the affine restrictions as equalities with zero right side.
            if affine[j]:
                row.extend([row_start + len(local) + j] * 3)
                col.extend((2 * i + j, 2 * len(replies) + j, 2 * len(replies) + j + 2))
                value.extend((1, t / q - 1, -t / q))
    matrix = coo_matrix((value, (row, col)), shape=(bounds.size, 2 * len(replies) + 4)).tocsr()
    rows = np.arange(bounds.size).reshape(bounds.shape)
    equalities = rows[:, len(local):][:, affine].ravel()
    variables = [(0, q - t) if j == 0 else (0, 1 - q) for t in replies for j in range(2)]
    variables.extend(((0, q), (0, 1 - q), (0, 0), (0, 1 - q)))
    inequalities = rows[:, :len(local)].ravel()
    result = linprog(np.zeros(len(variables)), A_ub=matrix[inequalities], b_ub=bounds.ravel()[inequalities],
                     A_eq=matrix[equalities] if equalities.size else None,
                     b_eq=np.zeros(equalities.size) if equalities.size else None,
                     bounds=variables, options={"primal_feasibility_tolerance": 1e-9})
    assert result.status in (0, 2), result.message
    return result.success


def exact_checks(q, beta):
    r = 1 - q
    z, excess = q - PLATEAU, r - PLATEAU
    slope = excess / (2 * q - PLATEAU)
    delta_a = slope * z
    delta_b = z * excess / (q + 4 * z)
    t = (z + 2 * delta_b) / q
    k, low_c, high_c = remote_regret_bracket(q, beta)
    excess_a = pressure(PLATEAU + delta_a, beta) - pressure(PLATEAU, beta)
    excess_b = pressure(PLATEAU + delta_b, beta) - pressure(PLATEAU, beta)
    reply_grid = {q * i / 128 for i in range(129)} | {z, PLATEAU, excess, r}
    for read, bound in enumerate((excess_a, excess_b, high_c)):
        restricted_losses = []
        for reply in sorted(reply_grid):
            if read == 0:
                b, x = slope * (q - reply), excess - delta_a
                a, c = reply, q - reply - b
                unrestricted = (reply, max(0, PLATEAU - reply),
                                q - reply - max(0, PLATEAU - reply), excess, r - excess)
            elif read == 1:
                b, c, x = reply, t * (q - reply), excess - delta_b
                a = q - reply - c
                c_opt = min(z, (q - reply) / 2)
                unrestricted = (q - reply - c_opt, reply, c_opt, excess, r - excess)
            else:
                a, b, c, x = q - reply, F(0), reply, k * (q - reply)
                x_opt = max(0, (r - reply) / 2)
                unrestricted = (q - reply, F(0), reply, x_opt, r - x_opt)
            state = (a, b, c, x, r - x)
            for candidate in (state, unrestricted):
                assert min(candidate) >= 0 and sum(candidate[:3]) == q and sum(candidate) == 1
            restricted_losses.append(direct_pressure(state, beta) - direct_pressure(unrestricted, beta))
        assert max(restricted_losses) == bound
    return (excess_a, excess_b, low_c, high_c), sorted(reply_grid)


def direct_pressure(state, beta):
    pressures = []
    for start in range(-1, max(COLUMNS) + 1):
        conductance = sum(share * (1 - beta if col in (start, start + 1) else 1)
                          for col, share in zip(COLUMNS, state, strict=True))
        pressures.append(1 / conductance)
    return max(pressures)


if __name__ == "__main__":
    scenarios = [(F(3, 5), F(1, 2)), (F(51, 100), F(1, 5)), (F(11, 20), F(4, 5)),
                 (F(13, 20), F(1, 5)), (F(33, 50), F(9, 10))]
    for q, beta in scenarios:
        (loss_a, loss_b, low_c, high_c), reply_grid = exact_checks(q, beta)
        replies = np.array(reply_grid, dtype=float)
        for read, full_loss in enumerate((loss_a, loss_b, high_c)):
            relevant_region = 1 if read == 2 else 0
            data = independent_optima(float(q), read, replies)
            for affine in CLASSES.values():
                required = full_loss if affine[relevant_region] else 0
                assert grid_feasible(float(q), float(beta), float(required) + 2e-8, replies, data, affine)
                if required:
                    assert not grid_feasible(float(q), float(beta), float(required) - 2e-8, replies, data, affine)
        print(f"q={q}, beta={beta}, all-affine losses (%): "
              f"{100 * float(loss_a):.6f}, {100 * float(loss_b):.6f}, {100 * float(high_c):.6f}")
    print("Five settings, all three read locations and all four classes independently checked.")
