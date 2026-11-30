"""Instrumented catalogue oracle. Exact audit values are never parameters."""
from time import perf_counter

import numpy as np

from qualify import field, intervals, risk
from multigoal import choose
from decision import candidates, conic_tighten, decision, implied_scalar_bounds, width_plan


class DecisionJudge:
    def __init__(self, kind, relative_tolerance=.009, diagnostics=True):
        if kind not in ('field_width', 'field_plan', 'scalar_ratio', 'scalar_cone'):
            raise ValueError(kind)
        self.kind = kind
        self.relative_tolerance = relative_tolerance
        self.memory = []
        self.diagnostics = diagnostics

    def check(self, cat, rho, k, target, first=None, cold_nominal=False):
        begin = perf_counter()
        base = 1e-9 + (1-1e-9) * rho**3
        young = cat.maps * base
        inv = 1/young
        scale = np.sqrt(inv.max(axis=1)/cat.lam)
        n = len(young)
        pending = np.ones(n, dtype=bool)
        lo, hi = np.zeros(n), np.full(n, np.inf)
        acquired, observed, seen = [], [], []
        last = np.zeros(n, dtype=int)
        lp_count = 0
        is_field = self.kind.startswith('field')
        def incorporate(w):
            if is_field:
                low, high = intervals(w, young, inv, scale, 'transport')
            else:
                low, high = implied_scalar_bounds(young, inv, w)
                observed.append(w)
            np.maximum(lo, low, out=lo)
            np.minimum(hi, high, out=hi)

        def query(i):
            coeff = base if i is None else young[i]
            w = field(cat, coeff)
            if not is_field:
                one_low, one_high = intervals(w, coeff[None, :], (1/coeff)[None, :],
                                              np.array([1/np.sqrt(cat.lam*coeff.min())]), 'transport')
                w = (coeff, float(one_low[0]), float(one_high[0]))
            incorporate(w)
            acquired.append(w)
            if i is not None:
                pending[i] = False
                seen.append(int(i))

        def tighten():
            if self.kind == 'scalar_cone':
                return conic_tighten(young, observed, lo, hi, k, target, pending, last)
            return 0

        for w in self.memory:
            incorporate(w)
        startup = int(not self.memory)
        if startup:
            query(None if cold_nominal else first)
        lp_count += tighten()
        active = candidates(lo, hi, pending, k, target)
        budget = int(sum(active))
        tolerance = self.relative_tolerance * target
        plan = np.array([], dtype=int)
        plan_budget = None
        if self.kind == 'field_plan':
            if decision(lo, hi, k, target) is None:
                # Previously solved entries have tiny numerical intervals. Plan
                # in the ideal point-query box; track their outward slack below.
                point_hi = np.where(pending, hi, lo)
                plan = width_plan(lo, point_hi, k, tolerance)
            plan_budget = len(plan)
        use_plan = plan_budget is not None and plan_budget < budget
        remaining = iter(map(int, plan))
        extra = []
        fallback = False
        # On the identical subsequent query transcript, retain only guarded scalar
        # work and modulus-ratio propagation from the same public starting box.
        if self.diagnostics:
            ratio_lo, ratio_hi = lo.copy(), hi.copy()
        cert_path = [budget]
        if self.diagnostics:
            initial_lo, initial_hi = lo.copy(), hi.copy()
        while decision(lo, hi, k, target) is None and pending.any():
            if not active.any():
                break  # Solved numerical intervals alone straddle the boundary.
            i = next(remaining, None) if use_plan else None
            if i is None:
                fallback |= use_plan
                i = choose(lo, hi, k, pending, 'width')
            if (not use_plan or fallback) and not active[i]:
                # Guarded solved leaders can straddle equality. Keep the
                # numerical fallback inside the proven eligible set.
                ids = np.flatnonzero(active)
                i = int(ids[np.argmax(hi[ids] / np.maximum(lo[ids],1e-30))])
            assert pending[i]
            query(i)
            if is_field and self.diagnostics:
                own_l, own_h = intervals(acquired[-1], young[i:i+1], inv[i:i+1], scale[i:i+1], 'transport')
                rl, rh = implied_scalar_bounds(young, inv, (young[i], float(own_l[0]), float(own_h[0])))
                ratio_lo = np.maximum(ratio_lo, rl)
                ratio_hi = np.minimum(ratio_hi, rh)
            extra.append(i)
            lp_count += tighten()
            active = candidates(lo, hi, pending, k, target)
            if self.diagnostics:
                cert_path.append(int(active.sum()))
        answer = decision(lo, hi, k, target)
        self.memory = (self.memory + acquired)[-6:]
        if not self.diagnostics:
            return answer, lo, hi, seen
        guard = float(max(hi[~pending] - lo[~pending], default=0.))
        stats = dict(startup=startup, extra=len(extra), factors=startup+len(extra),
                     unconditional=budget, width_plan=plan_budget, use_plan=use_plan,
                     fallback=fallback, queried=seen, candidate_path=cert_path,
                     initial_lower=risk(initial_lo,k), initial_upper=risk(initial_hi,k),
                     last_lower=risk(lo,k), last_upper=risk(hi,k), solved_guard=guard,
                     seconds=perf_counter()-begin, lp=lp_count,
                     scalar_replay=decision(ratio_lo,ratio_hi,k,target) if is_field else None)
        return answer, lo, hi, stats
