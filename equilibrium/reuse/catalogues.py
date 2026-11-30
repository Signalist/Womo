"""Exhaust raw four-label catalogues, including dominated and unequal-size footprints."""
from collections import Counter
from fractions import Fraction as F
from itertools import permutations, accumulate
from operator import or_
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
FOOTPRINTS=range(16)
ORDERS=[tuple(accumulate((1<<j for j in p),or_)) for p in permutations(range(4))]
COUNT_MASKS=[[sum(1<<e for e in FOOTPRINTS if (e&s).bit_count()==v)
              for v in range(5)] for s in FOOTPRINTS]


def reduction(raw):
    return tuple(e for e in raw if not any(f!=e and f&e==f for f in raw))


def failed_exchange(bases):
    minimum=min(e.bit_count() for e in bases)
    for a in bases:
        if a.bit_count()!=minimum:
            continue
        for b in bases:
            for i in range(4):
                bit=1<<i
                if not (a&bit) or b&bit:
                    continue
                fixed=a^bit
                h=sum(1<<j for j in range(4) if not fixed&(1<<j) and fixed|(1<<j) in bases)
                if b&h:
                    continue
                local=0
                for e in bases:
                    local|=e
                m=local & ~(fixed|h)
                assert bit&h and (b&m).bit_count()>=2
                d=1+6*h.bit_count()+4*m.bit_count()
                assert F(d-4,d-7)**2<=F(121,64)
                for e in bases:
                    if e&h:
                        assert not b&h
                    else:
                        assert (e&m).bit_count()>=2 and a&(h|m)==bit
                return [a,b,i,h,m]
    return None


def greedy_on_original(family):
    # Direct comparison, without reducing the catalogue or invoking basis exchange.
    choices=[next(family&block for block in levels if family&block) for levels in COUNT_MASKS]
    for order in ORDERS:
        optimal=family
        for prefix in order:
            optimal &= choices[prefix]
        if not optimal:
            return False
    return True


def main():
    unique={}
    counts=Counter()
    for family in range(1,2**16):
        raw=tuple(e for e in FOOTPRINTS if family&(1<<e))
        base=reduction(raw)
        if base not in unique:
            witness=failed_exchange(base)
            assert witness is not None or len({e.bit_count() for e in base})==1
            unique[base]=witness
        witness=unique[base]
        assert greedy_on_original(family)==(witness is None)
        if witness is not None:
            # Original positive shares may always move to an included minimal footprint.
            assert all(any(f&e==f for f in base) for e in raw)
        counts['positive' if witness is None else 'negative']+=1
    out=dict(raw=dict(counts),minimal=[dict(footprints=tuple(b),witness=v) for b,v in unique.items()])
    (HERE/'catalogues.json').write_text(json.dumps(out,separators=(',',':'))+'\n')
    print(counts,'minimal families',len(unique),'negative',sum(v is not None for v in unique.values()))


if __name__=='__main__':
    main()
