"""Verify the interval packings and decoded reports with a separate grid dynamic program."""
from fractions import Fraction as F
from math import ceil, floor
from struct import Struct

import numpy as np

from pressure_gap import HERE, UNIT, read
from read_one import LIMIT
from regional_read_compile import STEP

GRID = 256


def curves(records):
    fields = [c for r in records for c in r['curves']]
    low = np.array([c['low'] for c in fields])
    high = np.array([c['high'] for c in fields])
    minimum = np.array([c['minimum'] for c in fields])
    turns = [F(c['turn']) for c in fields]
    labels = [(r['site'],r['grid'],r['column'],c['k'],c['assembly'])
              for r in records for c in r['curves']]
    return low, high, minimum, turns, labels


def compare_partition(records, proof):
    low, high, minimum, turns, labels = curves(records)
    turn_floor = np.array(list(map(floor,turns)))[:,None]
    turn_ceil = np.array(list(map(ceil,turns)))[:,None]
    best = np.full(GRID+1,GRID+1)
    best[0] = 0
    for left in range(GRID):
        targets = np.arange(left+1,GRID+1)
        outer = np.maximum.accumulate(high[:,left:],axis=1)[:,1:]
        inside = (left<=turn_floor)&(turn_ceil<=targets)
        inner = np.where(inside,minimum[:,None],np.minimum(low[:,left,None],low[:,targets]))
        keeps = targets[np.all(outer-inner<=LIMIT,axis=0)]
        best[keeps] = np.minimum(best[keeps],best[left]+1)
    assert best[-1]==proof['upper']
    last = 0
    for w in proof['witnesses']:
        a,b = w['left'],w['right']
        assert last<=a<b<=GRID
        subject = labels.index(tuple(w['case']))
        gap = max(low[subject,a],low[subject,b])-min(high[subject,a:b+1])
        assert gap==w['gap'] and gap>LIMIT
        last = b
    assert len(proof['witnesses'])+1==proof['lower']


def check_packet(rows, packet, cuts, ratio=F(1)):
    assert sorted(set(cuts))==cuts and cuts[0]==0 and cuts[-1]==GRID
    assert list(packet[:len(cuts)-2])==cuts[1:-1]
    fmt = Struct('<'+str(2*(len(cuts)-1))+'I')
    left = len(cuts)-2
    for r in sorted(rows,key=lambda r:(r['site'],r['grid'],r['column'])):
        codes = fmt.unpack(packet[left:left+fmt.size])
        left += fmt.size
        low, high, minima, turns, labels = curves([r])
        index = 0
        for k in (1,2):
            for a,b in zip(cuts,cuts[1:]):
                value = codes[index]*STEP
                for i,(_,_,_,tail,_) in enumerate(labels):
                    if tail==k:
                        inner = minima[i] if a<=turns[i]<=b else min(low[i,a],low[i,b])
                        assert value<=inner
                        maximum = UNIT+int(high[i,a:b+1].max())
                        assert maximum-ratio*(UNIT+value)<=LIMIT
                index += 1
    assert left==len(packet)



def main():
    rows = read('regional-code-envelopes.json.gz')['rows']
    archive = read('regional-code-proofs.json.gz')
    for row, proof in zip(rows,archive[:-1],strict=True):
        assert all(row[k]==proof[k] for k in ('site','grid','column'))
        compare_partition([row],proof)
    common = archive[-1]
    compare_partition(rows,common)
    packet = (HERE/'regional-code-tables.bin').read_bytes()
    check_packet(rows,packet,common['cuts'])
    adjusted = HERE/'regional-calibrated-tables.bin'
    if adjusted.exists():
        packet = adjusted.read_bytes()
        n = (len(packet)+1)//(1+8*len(rows))
        assert n*(1+8*len(rows))-1==len(packet)
        cuts = [0,*packet[:n-1],GRID]
        check_packet(rows,packet,cuts,F(9999,10001))
    print('12 cases, common partitions and all packed bounds checked')


if __name__=='__main__':
    main()
