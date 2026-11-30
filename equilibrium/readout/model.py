"""Public Darcy calibration, admissible spatial sums, and finite decision trees."""
import hashlib
import json
import sys
from itertools import combinations
from pathlib import Path
from time import perf_counter
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "decision"))
import darcy

THRESHOLDS = [1.155997, 1.174155, 1.184570, 1.195509, 1.222198]
POSITIONS = []
CARDINAL = []
for group in darcy.ORBIT_MASKS:
    cells = np.flatnonzero(group).tolist()
    for choice in combinations(cells, len(cells) // 2):
        if choice in (tuple(c for c in cells if c % 16 >= 8), tuple(c for c in cells if c // 16 < 8)):
            CARDINAL.append(len(POSITIONS))
        POSITIONS.append(choice)
HIST = POSITIONS.index(tuple(np.flatnonzero(darcy.HALF)))
assert len(POSITIONS) == 2008 and HIST in CARDINAL
BY_SIZE = [(idx, np.array([POSITIONS[i] for i in idx])) for size in (2, 4)
           if (idx := [i for i,c in enumerate(POSITIONS) if len(c) == size])]
MASKS = darcy.masks()
DISTINCT = {darcy.transform(m,g).tobytes(): darcy.transform(m,g) for m in MASKS for g in range(8)}
assert len(DISTINCT) == 8
INVERSE = [[next(k for k,m in DISTINCT.items() if np.array_equal(darcy.transform(m,g),patch))
            for patch in MASKS] for g in range(8)]
ARMS = ('pooled', 'historical', 'selected', 'full', 'hosted')

def save(name, obj):
    path = HERE / name
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, separators=(',', ':'), allow_nan=False)+'\n')
    tmp.replace(path)

def crop(raw, core, index, law):
    z, y, x = 12 + 11*index, 40 + 64*(index % 4), 64 + 64*((index//4) % 4)
    block = 4
    if core == 'bei':
        z, y, x, block = 2*z, 2*y+16, 2*x+16, 6
    cut = raw[z,y:y+16*block,x:x+16*block]
    solid = (cut == (1 if core == 'berea' else 0)).reshape(16,block,16,block).mean(axis=(1,3))
    phase = solid if law == 'solid' else 1-solid
    return .2+1.8*phase, dict(zyx=[z,y,x], sha256=hashlib.sha256(cut.tobytes()).hexdigest(),
                              pore_fraction=float(1-solid.mean()))

def volume(core):
    if core == 'berea':
        return darcy.volume('berea')
    return np.memmap(HERE.parents[1]/'.cache/readout/Bei.raw',dtype='u1',mode='r',shape=(800,800,800))

def calibrate(material):
    start = perf_counter()
    scale, energy = darcy.solve(material)
    lib = {k: darcy.solve(material*np.where(mask,.18,1.))[0]/scale for k,mask in DISTINCT.items()}
    scores = np.array([[lib[key] for key in row] for row in INVERSE])
    return scale, energy, scores, perf_counter()-start

def signature(arm, energy, scale, position):
    if arm in ('full', 'hosted'):
        vals = darcy.quantize(energy.ravel()/scale)
    else:
        vals = darcy.quantize((darcy.ORBIT_MASKS*energy).sum(axis=(1,2))/scale)
        if arm != 'pooled':
            extra = energy.ravel()[list(POSITIONS[position])].sum()
            vals = np.append(vals, darcy.quantize(extra/scale))
    return vals.astype('>i4').tobytes()

def read_codes(energy, scale):
    energies = np.stack([darcy.transform(energy,g).ravel() for g in range(8)])
    codes = np.empty((len(POSITIONS),8), dtype=np.int64)
    for idx, cells in BY_SIZE:
        codes[idx] = darcy.quantize(energies[:,cells].sum(axis=-1)/scale).T
    return codes

def public_policy(signals, scores, target):
    roots = darcy.branches(range(8), signals)
    codes = darcy.quantize(scores)
    labels = tuple(bool(v) for v in (scores.max(axis=1) <= target))
    plan = darcy.planner(codes, labels)
    def tree(group):
        _, j = plan(group)
        if j is None:
            return labels[group[0]]
        return j, {int(k):tree(sub) for k,sub in darcy.branches(group,codes[:,j]).items()}
    return {key:tree(group) for key,group in roots.items()}

def simulate(policy, signals, scores):
    codes = darcy.quantize(scores)
    paths = []
    for g,signal in enumerate(signals):
        node = policy[signal]
        path = []
        while isinstance(node, tuple):
            j, children = node
            path.append(j)
            node = children[int(codes[g,j])]
        paths.append(path)
    return paths
