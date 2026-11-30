"""Select a regional energy record using only public material multipliers."""
from dataclasses import dataclass
from itertools import combinations, product
import numpy as np

PAIRS = tuple(combinations(range(4),2))
# All partitions of four cells, with deterministic row-major tie breaking.
PATTERNS = np.array(sorted((p for p in product(range(4),repeat=4)
    if p[0]==0 and all(p[i]<=1+max(p[:i]) for i in range(1,4))),
    key=lambda p:(max(p),p)),dtype=np.uint8)
SIZES = PATTERNS.max(axis=1)+1
JOINED = np.array([[p[i]==p[j] for i,j in PAIRS] for p in PATTERNS])
MASK = np.array([sum(int(v)<<i for i,v in enumerate(row)) for row in JOINED],dtype=np.uint8)
TABLE = np.array([np.flatnonzero((MASK & mask)==0)[0] for mask in range(64)],dtype=np.uint8)


def tiles(ny):
    if ny < 2 or ny%2:
        raise ValueError('A positive, even mesh height is required for four-cell tiles.')
    return np.arange(2*ny*ny).reshape(ny//2,2,ny,2).transpose(0,2,1,3).reshape(-1,4)


@dataclass
class Layout:
    codes: np.ndarray
    index: np.ndarray
    order: np.ndarray
    starts: np.ndarray
    reps: np.ndarray
    log_error: float

    @property
    def count(self):
        return len(self.reps)


def decode(codes,ny,error):
    t=tiles(ny)
    codes=np.asarray(codes,dtype=np.uint8)
    if codes.shape!=(len(t),) or np.any(codes>=len(PATTERNS)):
        raise ValueError('Invalid public partition code.')
    sizes=SIZES[codes].astype(int)
    index=np.empty(t.size,dtype=int)
    index[t]=(np.cumsum(sizes)-sizes)[:,None]+PATTERNS[codes]
    order=np.argsort(index,kind='stable')
    starts=np.flatnonzero(np.r_[True,np.diff(index[order])!=0])
    return Layout(codes,index,order,starts,order[starts],float(error))


class CataloguePlan:
    def __init__(self,maps,ny):
        self.ny=ny
        t=tiles(ny)
        a=np.asarray(maps,dtype=float)
        if a.ndim!=2 or not len(a) or a.shape[1]!=t.size or not np.isfinite(a).all() or (a<=0).any():
            raise ValueError('Expected finite positive scenario-by-element material multipliers.')
        logs=np.log(a[:,t])
        distances=[]
        for i,j in PAIRS:
            z=logs[:,:,i]-logs[:,:,j]
            # Nominal map of ones contributes a zero contrast.
            distances.append(np.maximum(0,z.max(0))-np.minimum(0,z.min(0)))
        self.d=np.column_stack(distances)
        # A floating subtraction can erase tiny differences. Distinct public
        # nominal-to-member profiles must never enter an exact merge.
        guard=32*np.finfo(float).eps*(1+np.max(abs(logs),axis=(0,2)))
        for edge,(i,j) in enumerate(PAIRS):
            different=np.any(a[:,t[:,i]]!=a[:,t[:,j]],axis=0)
            self.d[different,edge]+=guard[different]
        self.elements=t.size

    def _codes(self,radius):
        conflict=self.d>radius
        return TABLE[conflict @ (1<<np.arange(6))]

    def tolerance(self,epsilon):
        if not np.isfinite(epsilon) or epsilon<0:
            raise ValueError('Expected a nonnegative relative endpoint tolerance.')
        return self._layout(self._codes(np.log1p(epsilon)))

    def _layout(self,codes):
        delta=np.max(np.where(JOINED[codes],self.d,0.))
        return decode(codes,self.ny,delta)

    def cap(self,values):
        if not isinstance(values,(int,np.integer)) or values<len(self.d):
            raise ValueError(f'Reusable regional records need at least {len(self.d)} energy values.')
        breaks=np.unique(np.r_[0.,self.d.ravel()])
        left,right=0,len(breaks)-1
        while left<right:
            mid=(left+right)//2
            if int(SIZES[self._codes(breaks[mid])].sum())<=values:
                right=mid
            else:
                left=mid+1
        return self._layout(self._codes(breaks[left]))


@dataclass
class Choice:
    kind: str
    values: int
    layout: object = None


def select(maps,ny,*,scope='reuse',objective='size',epsilon=None,cap=None):
    """Value counts exclude the two guard scalars common to every record.

    size: minimize values at epsilon, then enforce cap if supplied.
    cap only: minimize worst multiplicative endpoint change, then values.
    local: keep the native full record without analyzing public maps.
    """
    if scope not in ('fixed','reuse') or objective not in ('size','local'):
        raise ValueError('Unknown reuse scope or objective.')
    n,e=maps.shape
    if e!=2*ny*ny or not n:
        raise ValueError('Shape of the shared catalogue must match the mesh.')
    if objective=='local':
        if cap is not None or epsilon is not None:
            raise ValueError('Use the size objective when imposing an output constraint.')
        return Choice('full',e)
    if epsilon is None and cap is None:
        epsilon=0.
    if cap is not None and (not isinstance(cap,(int,np.integer)) or cap<1):
        raise ValueError('A cap must be a positive integer.')
    if epsilon is not None and (not np.isfinite(epsilon) or epsilon<0):
        raise ValueError('Expected a finite, nonnegative tolerance.')
    # A fixed catalogue admits an exact source-local projection. When even the
    # coarsest tile representation is larger, no graph construction is needed.
    if scope=='fixed' and 2*n<=e//4 and (cap is None or 2*n<=cap):
        return Choice('project',2*n)
    if cap is not None and epsilon is None and scope=='fixed' and 2*n<=cap:
        epsilon=0.
    plan=CataloguePlan(maps,ny)
    if cap is not None and cap<e//4 and scope=='fixed' and 2*n<=cap:
        return Choice('project',2*n)
    layout=plan.cap(cap) if epsilon is None else plan.tolerance(epsilon)
    if (scope=='fixed' and (2*n<layout.count or (2*n==layout.count and layout.log_error>0))
            and (cap is None or 2*n<=cap)):
        return Choice('project',2*n)
    if cap is not None and layout.count>cap:
        raise ValueError(f'Accuracy needs {layout.count} regional energy values, cap is {cap}.')
    return Choice('full',e) if layout.count==e else Choice('region',layout.count,layout)
