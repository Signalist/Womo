"""Fit sparse regional responses against the original conditional pressure optimum."""
from fractions import Fraction as F
from time import process_time

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix, vstack

from absolute import shares, tail_costs
from compromise import Program, partition
from compromise_verify import ALLOCATION, POINT, Q, UNIT, WEIGHT
from delivery_pump import dual_lower
from local import M
from read_one import LIMIT, condition
from regional_price import blocks


def references(row,loc,positions,budget):
    result={}
    for s in positions:
        sub=condition(row,loc,s)
        m=[F(v,Q) for v in sub['mass']]
        b=[F(v,Q) for v in sub['background']]
        program=Program(sub)
        ref={}
        for k in (1,2):
            alt,_=program.solve(np.array([k]),None,32)
            upper=tail_costs([v/2 for v in shares(sub,alt['x'])])[k-1]
            ref[k]=(dual_lower(sub,m,b,k,alt)/UNIT,float(upper),alt['x'])
        result[s]=ref
        budget['lp']+=program.calls
    return result


class Space:
    def __init__(self,row,loc,knots,kind,pools):
        self.q=row['mass'][loc[0]]
        self.knots=knots
        self.ts=[F(s,self.q) for s in knots]
        self.rows=[condition(row,loc,s) for s in knots]
        self.cols=self.rows[0]['columns']
        self.groups=[]
        # Each variable is a nonnegative fraction. Baseline variables choose
        # singleton columns or the pooled total. Only a pool can change internally.
        count=0
        for g,cols in enumerate(self.cols):
            pool=pools.get(g,())
            choices=blocks(cols,pool)
            sources=[]
            if row['mass'][g]:
                mode_g=kind if isinstance(kind,str) else kind[g]
                modes=['fixed'] if mode_g=='fixed' else (['left'] if g==loc[0] else ['left','right'])
                for mode in modes:
                    sl=slice(count,count+len(choices))
                    count=sl.stop
                    if mode=='fixed':
                        mass=[F(r['mass'][g]) for r in self.rows]
                    elif mode=='left':
                        mass=[(1-t)*row['mass'][g] for t in self.ts]
                    else:
                        mass=[t*row['mass'][g] for t in self.ts]
                    sources.append((sl,mass))
            free=[]
            if pool and sources:
                for _ in knots:
                    free.append(slice(count,count+len(pool)))
                    count+=len(pool)
            self.groups.append((choices,sources,free))
        n=count
        self.maps=np.zeros((len(knots),M,n))
        self.bg=np.asarray([r['background'] for r in self.rows])/Q
        eq,rhs=[],[]
        for g,(choices,sources,free) in enumerate(self.groups):
            for sl,mass in sources:
                constraint=np.zeros(n)
                constraint[sl]=1
                eq.append(constraint); rhs.append(1.)
                for i,m in enumerate(mass):
                    for j,choice in enumerate(choices):
                        if len(choice)==1:
                            c=choice[0]
                            self.maps[i,c:c+2,sl.start+j]=float(m/Q)
            for i,sl in enumerate(free):
                constraint=np.zeros(n)
                constraint[sl]=1
                for cat,mass in sources:
                    constraint[cat.stop-1]=-float(mass[i]/row['mass'][g])
                eq.append(constraint); rhs.append(0.)
                for j,c in enumerate(choices[-1]):
                    self.maps[i,c:c+2,sl.start+j]=row['mass'][g]/Q
        self.eq=csr_matrix(np.pad(np.array(eq),((0,0),(0,1))))
        self.rhs=np.asarray(rhs)
        self.n=n

    def interpolate_pool(self,g,nodes):
        """Constrain one pool's actual column masses to interpolate on a coarser grid."""
        free=self.groups[g][2]
        assert nodes==sorted(set(nodes)) and nodes[0]==self.knots[0] and nodes[-1]==self.knots[-1]
        fixed=[self.knots.index(s) for s in nodes]
        constraints=[]
        for left,right in zip(fixed,fixed[1:]):
            for i in range(left+1,right):
                t=float(F(self.knots[i]-self.knots[left],self.knots[right]-self.knots[left]))
                for j in range(free[i].stop-free[i].start):
                    eq=np.zeros(self.n+1)
                    eq[free[i].start+j]=1.
                    eq[free[left].start+j]=-(1-t)
                    eq[free[right].start+j]=-t
                    constraints.append(eq)
        if constraints:
            self.eq=vstack((self.eq,csr_matrix(constraints)),format='csr')
            self.rhs=np.r_[self.rhs,np.zeros(len(constraints))]

    def poses(self,positions):
        out={}
        for s in positions:
            j=max(0,np.searchsorted(self.knots,s,side='left')-1)
            t=(s-self.knots[j])/(self.knots[j+1]-self.knots[j])
            out[s]=((1-t)*self.maps[j]+t*self.maps[j+1],(1-t)*self.bg[j]+t*self.bg[j+1])
        return out

    def encode(self,params):
        def round_shares(sl):
            block=np.maximum(0,params[sl])
            return partition(block if np.any(block) else np.ones(len(block)),ALLOCATION)
        return [dict(base=[round_shares(sl) for sl,_ in sources],split=[round_shares(sl) for sl in free])
                for _,sources,free in self.groups]

    def allocations(self,encoded):
        assert len(encoded)==len(self.groups)
        ends=[[] for _ in self.knots]
        for g,((choices,sources,free),record) in enumerate(zip(self.groups,encoded,strict=True)):
            cols=self.cols[g]
            assert len(free)==len(record['split'])
            for vec in record['base']+record['split']:
                assert all(isinstance(v,int) and v>=0 for v in vec) and sum(vec)==ALLOCATION
            for i,node in enumerate(self.rows):
                totals=[F(0)]*len(choices)
                for (_,mass),v in zip(sources,record['base'],strict=True):
                    for j,w in enumerate(v):
                        totals[j]+=mass[i]*w
                by_col={}
                for group,total in zip(choices,totals,strict=True):
                    if len(group)==1:
                        by_col[group[0]]=total
                    else:
                        for c,w in zip(group,record['split'][i],strict=True):
                            by_col[c]=total*F(w,ALLOCATION)
                assert sum(by_col.values())==node['mass'][g]*ALLOCATION
                ends[i].extend(by_col[c] for c in cols)
        return ends


def fit(space,refs,budget,*,unrestricted_knots=False,max_steps=65):
    poses=space.poses(refs)
    cuts=[]; bounds=[]; meta=[]
    # A feasible start fixes all proportions uniformly.
    x=np.zeros(space.n)
    for choices,sources,free in space.groups:
        for sl,_ in sources:
            x[sl]=1/len(choices)
        for i,sl in enumerate(free):
            total=sum(float(m[i])*x[cat.stop-1] for cat,m in sources)
            gmass=max(sum(float(m[j]) for _,m in sources) for j in range(len(space.knots)))
            x[sl]=total/(gmass*(sl.stop-sl.start))
    value=0.
    proof=[]
    for _ in range(max_steps):
        before=len(cuts)
        for s,(matrix,b) in poses.items():
            y=matrix@x+b
            order=np.argsort(-y,kind='stable')
            for k,(lo,up,competitor) in refs[s].items():
                ids=order[:k]
                ref=up if unrestricted_knots else lo
                if np.mean(y[ids]/(2-y[ids]))-ref<=value+2e-10:
                    continue
                points=np.rint(POINT*np.clip(y[ids],0,1-1/POINT)).astype(int)
                h=points/POINT
                grad=2/(k*(2-h)**2)
                intercept=-np.mean((h/(2-h))**2)
                cuts.append(np.r_[grad@matrix[ids],-1.])
                bounds.append(ref-intercept-grad@b[ids])
                if unrestricted_knots:
                    meta.append(dict(s=s,k=k,beta='1/2',indices=ids.tolist(),
                                     points=points.tolist(),competitor=competitor))
        if len(cuts)==before:
            break
        if budget['lp']>=budget['max_lp'] or process_time()-budget['start']>=budget['cpu_cap']:
            raise TimeoutError('regional fitting budget')
        result=linprog(np.r_[np.zeros(space.n),1.],A_ub=csr_matrix(cuts),b_ub=bounds,
                       A_eq=space.eq,b_eq=space.rhs,bounds=(0,None),method='highs',
                       options={'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9})
        budget['lp']+=1
        if not result.success:
            raise RuntimeError(result.message)
        x,value=result.x[:-1],result.x[-1]
        if unrestricted_knots and value>LIMIT/UNIT+1e-8:
            active=np.flatnonzero(-result.ineqlin.marginals>1e-12)
            weights=partition(-result.ineqlin.marginals[active],WEIGHT)
            proof=[dict(weight=w,**meta[j]) for j,w in zip(active,weights,strict=True) if w]
            break
    return space.encode(x),float(value),proof
