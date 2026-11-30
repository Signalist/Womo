"""Compare four independently charged searches against an absolute pump limit."""
import hashlib
import json
from time import perf_counter, process_time

import numpy as np

from physics import HERE, N, Independent, Plenum, trial_bounds
from service import volume
from strip_model import K, MAPS, tail
from strips import Library, PAD, qualify

METHODS = ('direct', 'regional', 'ordered', 'full')
LIMIT = 1.  # 100 Pa in units of the homogeneous reference pressure.


def section(raw, core, i):
    z, y, x = 15 + 11*i, 40 + 64*(i % 4), 64 + 64*((i // 4) % 4)
    block, pore = 2, 0
    if core == 'bei':
        z, y, x = 2*z + 16, 2*y + 16, 2*x + 16
        block, pore = 3, 1
    cut = raw[z, y:y+N*block, x:x+N*block]
    phi = (cut == pore).reshape(N, block, N, block).mean(axis=(1, 3))
    return .7 + 1.8*phi, dict(zyx=[z,y,x], hash=hashlib.sha256(cut.tobytes()).hexdigest(),
                              pore_fraction=float(phi.mean()))


def proposals(base):
    candidates = []
    for tile in range(16):
        y, x = divmod(tile, 4)
        a = base.copy()
        a[8*y:8*y+8, 8*x:8*x+8] = 2.5
        score = float((1 / a.mean(axis=0)).mean())
        candidates.append((score, tile, a))
    return sorted(candidates, key=lambda c: (c[0], c[1]))


class TimedSolves:
    def __init__(self, solver):
        self.solver = solver
        self.seconds = []
        self.scores = []

    def solve(self, material):
        start = perf_counter()
        pressure, energy = self.solver.solve(material)
        self.seconds.append(perf_counter() - start)
        self.scores.append(pressure)
        return pressure, energy

    def pressure(self, material):
        start = perf_counter()
        pressure = self.solver.pressure(material)
        self.seconds.append(perf_counter() - start)
        self.scores.append(pressure)
        return pressure


class TimedCoverage:
    def __init__(self, cover):
        self.cover = cover
        self.seconds = 0.
        self.calls = 0

    def value(self, mass, k, weak):
        start = perf_counter()
        value = self.cover.value(mass, k, weak)
        self.seconds += perf_counter() - start
        self.calls += 1
        return value


def library_for(method):
    if method == 'direct':
        return None
    lib = Library(method)
    if method == 'ordered':
        for source, table in lib.tables.items():
            lib.tables[source] = (*table[:-1], TimedCoverage(table[-1]))
    return lib


def direct_test(timed, a, lower, upper):
    lower, upper = lower.copy()-PAD, upper.copy()+PAD
    unused = np.ones(N, dtype=bool)
    path = []
    while tail(lower) <= LIMIT and tail(upper) > LIMIT:
        if not unused.any():
            raise ArithmeticError('pump ceiling within the numerical allowance')
        j = int(np.argmax(np.where(unused, upper, -np.inf)))
        p = timed.pressure(a * MAPS[j])
        lower[j], upper[j] = p-PAD, p+PAD
        path.append([j, tail(lower), tail(upper)])
        unused[j] = False
    return bool(tail(upper) <= LIMIT), path


def search(base, method, solver, lib):
    start = perf_counter()
    bank = proposals(base)
    visited = []
    selected = None
    for _, tile, a in bank:
        timed = TimedSolves(solver)
        lower, upper = trial_bounds(a)
        pre = [tail(lower)-PAD, tail(upper)+PAD]
        path = []
        if pre[0] > LIMIT or pre[1] <= LIMIT:
            yes = pre[1] <= LIMIT
        elif method == 'direct':
            yes, path = direct_test(timed, a, lower, upper)
        else:
            result = qualify(timed, a, method, LIMIT, lib, physical_bounds=(lower, upper))
            scale = timed.scores[0]
            path = [[source, lo*scale, hi*scale] for source,lo,hi,c in result['path']]
            yes = result['yes']
        visited.append(dict(tile=tile, pre=pre, path=path, score=timed.scores,
                            solve_s=timed.seconds, yes=bool(yes)))
        if yes:
            selected = tile
            break
    return dict(tile=selected, visited=visited, search_s=perf_counter()-start)


def audit_design(a, verifier, refined=False):
    if refined:
        def refine(v):
            return v.repeat(2, axis=0).repeat(2, axis=1)
        return [verifier.pressure(refine(a*m)) for m in MAPS]
    return [verifier.pressure(a)] + [verifier.pressure(a*m) for m in MAPS]


def main():
    cpu = process_time()
    rng = np.random.default_rng(81072)
    solver, verifier, finer = Plenum(), Independent(N), Independent(2*N)
    libraries, setup = {}, {}
    for method in METHODS:
        start = perf_counter()
        libraries[method] = library_for(method)
        setup[method] = perf_counter()-start
    rows = []
    for core in ('berea', 'bei'):
        raw = volume(core)
        for i in range(16):
            start = perf_counter()
            base, meta = section(raw, core, i)
            read_s = perf_counter()-start
            bank = proposals(base)
            candidates = {tile:a for _,tile,a in bank}
            ordered = libraries['ordered']
            before = [(table[-1].calls, table[-1].seconds) for table in ordered.tables.values()]
            arms = {}
            for method in rng.permutation(METHODS).tolist():
                r = search(base, method, solver, libraries[method])
                verify_start = perf_counter()
                if r['tile'] is not None:
                    independent = [verifier.pressure(candidates[r['tile']]*m) for m in MAPS]
                    assert tail(independent) <= LIMIT
                r['verify_s'] = perf_counter()-verify_start
                arms[method] = r
            calls = sum(table[-1].calls-c for (c,_),table in zip(before,ordered.tables.values()))
            dp_time = sum(table[-1].seconds-s for (_,s),table in zip(before,ordered.tables.values()))
            truth = {tile:audit_design(a, verifier) for _,tile,a in bank}
            risks = {tile:tail(values[1:]) for tile,values in truth.items()}
            best = next((tile for _,tile,_ in bank if risks[tile] <= LIMIT), None)
            for arm in arms.values():
                assert arm['tile'] == best
                for item in arm['visited']:
                    tile = item['tile']
                    assert item['yes'] == (risks[tile] <= LIMIT)
                    assert item['pre'][0] <= risks[tile] <= item['pre'][1]
                    for j,(source,lo,hi) in enumerate(item['path']):
                        assert lo-1e-11 <= risks[tile] <= hi+1e-11
                        assert abs(item['score'][j]-truth[tile][source+1]) < 1e-10
            for reg, exact in zip(arms['regional']['visited'],arms['ordered']['visited'],strict=True):
                cheap_path = [v[0] for v in reg['path']]
                exact_path = [v[0] for v in exact['path']]
                assert reg['tile'] == exact['tile'] and exact_path == cheap_path[:len(exact_path)]
            refined = None if best is None else audit_design(candidates[best], finer, True)
            rows.append(dict(core=core, i=i, **meta, read_s=read_s, order=[tile for _,tile,_ in bank],
                             truth=truth, fine=refined, arms=arms, dp_calls=calls, dp_s=dp_time))
            if i % 4 == 3:
                print(core, i+1, flush=True)
    data = dict(limit_Pa=100., setup_s=setup, cpu_s=process_time()-cpu, rows=rows)
    tmp = HERE/'development.tmp'
    tmp.write_text(json.dumps(data, separators=(',',':'), allow_nan=False)+'\n')
    tmp.replace(HERE/'development.json')


if __name__ == '__main__':
    main()
