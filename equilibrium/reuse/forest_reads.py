"""Minimum local partition size and exact shared-witness checks for sliding obstructions."""
import csv
from fractions import Fraction as F
from functools import lru_cache
from itertools import chain, combinations
import sys
from time import process_time

from local import COLS, M
from read_one import ACTIVE, observe, state
from read_one_study import Independent, N, nominal_field, rock_windows, windows


def forest_check():
    edges = list(combinations(range(5), 2))
    @lru_cache(None)
    def pieces(mask):
        return [set(e) for j,e in enumerate(edges) if mask & (1 << j)]
    @lru_cache(None)
    def exchange(mask):
        family = pieces(mask)
        return all(any((a-{i})|{j} in family for j in b-a)
                   for a in family for b in family for i in a-b)
    @lru_cache(None)
    def partition_count(mask):
        if not mask:
            return 0
        sub, best = mask, len(edges)
        while sub:
            if exchange(sub):
                best = min(best, 1 + partition_count(mask ^ sub))
            sub = (sub-1) & mask
        return best
    checked = 0
    for mask in range(1, 1 << len(edges)):
        graph = pieces(mask)
        root = list(range(5))
        def find(v):
            while root[v] != v:
                v = root[v]
            return v
        for a,b in graph:
            a,b = find(a),find(b)
            if a == b:
                break
            root[a] = b
        else:
            covers = (set(c) for k in range(1,6) for c in combinations(range(5), k))
            cover = next(c for c in covers if all(c & e for e in graph))
            assert partition_count(mask) == len(cover)
            # If the instruments only return an individual edge mass, all
            # unread edges form one block.
            degree = max(sum(i in e for e in graph) for i in range(5))
            best = max(s.bit_count() for s in range(1,mask+1) if s & mask == s and exchange(s))
            assert best == degree
            checked += 1
    return checked


def balance(base, edges, order, y, left):
    """Peel a maximum-density interval; crossing edges are assigned to the outside."""
    if not order:
        return
    winner = None
    for i in range(len(order)):
        total = 0
        for j in range(i,len(order)):
            total += base[order[j]]
            if j > i:
                total += edges[order[j-1]]
            density = F(total,j-i+1)
            if winner is None or density > winner[0]:
                winner = (density,i,j)
    level, i, j = winner
    previous = 0
    for pos in range(i,j+1):
        v = order[pos]
        y[v] = level
        give_left = level-base[v]-previous
        if pos == j:
            assert give_left == 0
        else:
            assert 0 <= give_left <= edges[v]
            left[v] = give_left
            previous = edges[v]-give_left
    if i:
        v = order[i-1]
        base[v] += edges[v]
        left[v] = edges[v]
        balance(base,edges,order[:i],y,left)
    if j+1 < len(order):
        base[order[j+1]] += edges[order[j]]
        left[order[j]] = 0
        balance(base,edges,order[j+1:],y,left)


def common_witness(row, field):
    b = list(row['background'])
    remaining = []
    reads = 0
    for g in ACTIVE:
        cols = COLS[g]
        q = row['mass'][g]
        if len(cols) == 3:
            c = cols[0]
            value = observe(field, row, (g,c))
            b[c] += value
            b[c+1] += value
            q -= value
            cols = cols[1:]
            reads += 1
        assert len(cols) == 2 and cols[1] == cols[0]+1
        remaining.append((q,cols[0]))
    base, edge = b.copy(), [0]*(M-2)
    for q, c in remaining:
        base[c+1] += q
        edge[c] += q
    y, left = [None]*M, [None]*(M-2)
    working = base.copy()
    for parity in (0,1):
        balance(working,edge,list(range(parity,M,2)),y,left)
    rebuilt = base.copy()
    for c, w in enumerate(edge):
        assert 0 <= left[c] <= w
        rebuilt[c] += left[c]
        rebuilt[c+2] += w-left[c]
    assert rebuilt == y
    for threshold in set(y):
        cut = [int(x >= threshold) for x in y]
        minimum = sum(s*w for s,w in zip(cut,b,strict=True))
        minimum += sum(q*(cut[c+1]+min(cut[c],cut[c+2])) for q,c in remaining)
        assert minimum == sum(x for x,s in zip(y,cut,strict=True) if s)
    return reads, len(set(y))


def main():
    start = process_time()
    count = forest_check()
    engine = Independent(N)
    writer = csv.writer(sys.stdout,lineterminator='\n')
    writer.writerow(['source','index','additional_reads','distinct_verified_load_levels'])
    rows = 0
    for source,i,_,material in chain(windows(),rock_windows()):
        _,field = nominal_field(engine,material)
        reads, levels = common_witness(state(field),field)
        assert reads == 20
        writer.writerow([source,i,reads,levels])
        rows += 1
    assert rows == 117 and process_time()-start < 100
    print(f'{count} nonempty labelled forests and {rows} Darcy certificates verified in {process_time()-start:.2f} CPU s',
          file=sys.stderr)


if __name__ == '__main__':
    main()
