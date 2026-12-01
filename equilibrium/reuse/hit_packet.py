"""Solver-side sufficient summaries for the public tapered blockage catalogue."""
from fractions import Fraction as F
from itertools import accumulate

import numpy as np

from local import COLS, M, N
from read_one import ACTIVE

STEP = F(6522, 10_000_000)


def hit_sums(field):
    top = field[:N//2].sum(axis=0)
    bottom = field[N//2:].sum(axis=0)
    hits = np.zeros(M)
    hits[:-1] = top + bottom
    hits[1:] += top
    return hits


def pressure_packet(hits):
    codes = []
    for value in hits:
        n,d = float(value).as_integer_ratio()
        if not 0 <= n < d:
            raise ValueError('a finite strong-endpoint hit share must lie in [0,1)')
        denominator = STEP.numerator * (d-n)
        codes.append(-(-STEP.denominator*n // denominator))
    bits = max(codes).bit_length()
    if bits>32:
        return bytes([255])+np.asarray(hits,dtype='<f8').tobytes()
    packed=0
    for code in codes:
        packed=(packed<<bits)|code
    return bytes([bits])+packed.to_bytes((M*bits+7)//8,'big')


def codes_in(packet):
    width=packet[0]
    if width>32 or len(packet)!=1+(width*M+7)//8:
        raise ValueError('invalid binned summary')
    packed=int.from_bytes(packet[1:],'big')
    mask=(1<<width)-1
    return [(packed>>(j*width))&mask for j in reversed(range(M))]


def decode_pressure(packet):
    if packet[0]==255:
        hits=np.frombuffer(packet[1:],dtype='<f8')
        assert hits.size==M
        return hits,hits
    j=np.asarray(codes_in(packet),dtype='int64')
    def inverse(i):
        n=i*STEP.numerator
        return n/(STEP.denominator+n)
    lower=np.maximum(0.,np.nextafter(inverse(np.maximum(0,j-1)), -np.inf))
    upper=np.minimum(1.,np.nextafter(inverse(j),np.inf))
    return lower,upper


def half_packet(hits):
    approx=hits.astype('<f2')
    up=np.nextafter(approx,np.float16(np.inf))
    return np.where(approx.astype(float)<hits,up,approx).astype('<f2').tobytes()


def decode_half(packet):
    up=np.frombuffer(packet,dtype='<f2')
    assert up.size==M
    return np.maximum(0.,np.nextafter(up,np.float16(-np.inf)).astype(float)),up.astype(float)


def exact_hits(field):
    # Independent exact reduction of the stored FP64 element energies.
    p=list(map(F.from_float,field.ravel()))
    return [sum((p[y*N+x] for y in range(N) for x in range(N)
                 if x==j or (y<N//2 and x+1==j)),F(0)) for j in range(M)]


def audit(hits,field):
    true=exact_hits(field)
    discrepancy=max(abs(F.from_float(v)-t) for v,t in zip(hits,true,strict=True))
    assert float(discrepancy)<1e-12
    data=pressure_packet(hits)
    lo,hi=decode_pressure(data)
    assert np.all((lo<=hits)&(hits<=hi))
    if data[0]==255:
        pressure_width=F(0)
    else:
        codes=codes_in(data)
        for c,v in zip(codes,true,strict=True):
            assert max(0,c-1)*STEP <= v/(1-v) <= c*STEP
        pressure_width=max((c-max(0,c-1))*STEP for c in codes)
    low,up=decode_half(half_packet(hits))
    assert np.all((low<=hits)&(hits<=up))
    # For every beta, score order follows hit order, and the difference
    # between ordered interval ends is greatest in the beta -> 1 limit.
    intervals=zip(sorted(map(F.from_float,low),reverse=True),sorted(map(F.from_float,up),reverse=True),strict=True)
    gaps=[]
    for l,u in intervals:
        if u==1:
            return dict(bits=data[0],bytes=len(data),roundoff=float(discrepancy),
                        pressure_width=float(pressure_width),half_width=None)
        gaps.append(u/(1-u)-l/(1-l))
    half_width=max(v/k for k,v in enumerate(accumulate(gaps),1))
    return dict(bits=data[0],bytes=len(data),roundoff=float(discrepancy),
                pressure_width=float(pressure_width),half_width=float(half_width))


def release_ranks():
    # A left-to-right transfer within one regional block gives e_(c+2)-e_c.
    starts={x for g in ACTIVE for x in COLS[g] if x+1 in COLS[g]}
    assert starts==set(range(N-1))
    root=np.eye(M,dtype=int)
    top=root[:-1]+root[1:]
    conditional=np.stack([top[c]-top[COLS[g][0]] for g in ACTIVE for c in COLS[g][1:]])
    assert np.array_equal(top[1:]-top[:-1],root[2:]-root[:-2])
    # Without the coarse record one can move mass between any two cells.
    footprints=np.vstack((top,root[:-1]))
    cold=np.linalg.matrix_rank(footprints[1:]-footprints[0])
    warm=np.linalg.matrix_rank(conditional)
    assert (cold,warm)==(M,M-2)
    return dict(cold=int(cold),with_exact_coarse=int(warm))
