"""Classical simplex error test for a reply-only policy at unknown strength."""
import argparse
from fractions import Fraction as F
from pathlib import Path
from time import process_time

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix, diags, eye, hstack, vstack

from absolute import shares, tail_costs
from before_read import PUBLIC
from compromise import Program, partition
from compromise_verify import POINT, Q, WEIGHT, ceil_div
from continuum import ceil_units
from local import M, support
from pressure_gap import HERE, read
from read_one import LIMIT, MENU, condition, policies
from read_one_study import write
from reply_precision import FILE

OUTPUT=HERE/'simplex-39.json.gz'
SCALE=10**15


def inputs():
    case=next(r for r in read(PUBLIC.name) if r['panel']=='reservoir' and r['index']==39)
    row=case['row']
    idx=policies(row,case['coarse']['joint'])['priced']
    loc=MENU[idx]
    decisions={int(s):v['x'] for s,v in read(FILE.name)['knots'].items()}
    return row,loc,decisions


class Vertex:
    def __init__(self,row,loc,s,x,beta,affine_hits=None):
        self.row=condition(row,loc,s)
        self.beta=beta
        self.background=[v*beta/Q for v in self.row['background']]
        self.mass=[v*beta/Q for v in self.row['mass']]
        hits=shares(self.row,x) if affine_hits is None else affine_hits
        self.cost=tail_costs([beta*v for v in hits])


def dual_cap(vertices,k,w,t):
    """Reprice a single affine minorant on every vertex, with outward fixed-point arithmetic."""
    assert sum(w)==k*WEIGHT and min(w)>=0 and max(w)<=WEIGHT
    slopes=[]
    offset=0
    for weight,p in zip(w,t,strict=True):
        assert 0<=p<POINT
        den=(POINT-p)**2
        slopes.append(weight*(SCALE*POINT**2//den))
        offset-=weight*ceil_div(SCALE*p*p,den)
    gaps=[]
    for v in vertices:
        row=v.row
        value=support(row['mass'],row['background'],slopes,row['columns'])
        plane=(offset+v.beta*value/Q)/(SCALE*k*WEIGHT)
        gaps.append(v.cost[k-1]-plane)
    return max(0,ceil_units(max(gaps)))


class Simplex:
    def __init__(self,vertices):
        self.vertices=vertices
        # Include any region positive at some vertex, including the queried region
        # of an endpoint with zero residual mass.
        template=next((v.row for v in vertices if all(q or not any(u.row['mass'][g] for u in vertices)
                            for g,q in enumerate(v.row['mass']))),vertices[0].row)
        p=Program(template)
        self.keep=p.keep
        self.inc=p.inc
        nv=len(vertices)
        self.nv=nv
        d=self.inc.shape[1]
        self.d=d
        # Variables are barycentric weights, scaled hidden masses, scaled hits,
        # reciprocal epigraph heights, top-k threshold and hinge variables.
        n=nv+d+3*M+1
        self.n=n
        z=lambda rows,cols: csr_matrix((rows,cols))
        masses=csr_matrix(np.asarray([v.mass for v in vertices],float).T[p.keep])
        bg=csr_matrix(np.asarray([v.background for v in vertices],float).T)
        self.eq=vstack([
            hstack([np.ones((1,nv)),z(1,n-nv)]),
            hstack([-masses,p.groups,z(p.groups.shape[0],n-nv-d)]),
            hstack([-bg,-p.inc,eye(M),z(M,2*M+1)])],format='csr')
        self.rhs=np.zeros(self.eq.shape[0])
        self.rhs[0]=1
        self.hinge=hstack([z(M,nv+d+M),eye(M),-np.ones((M,1)),-eye(M)],format='csr')
        self.bounds=[(0,None)]*(nv+d+2*M)+[(None,None)]+[(0,None)]*M
        self.peak=np.max([np.asarray(v.background,float)+np.array([
            sum(float(n) for n,cols in zip(v.mass,v.row['columns'],strict=True) if j in cols or j-1 in cols)
            for j in range(M)]) for v in vertices],axis=0)
        self.points=np.linspace(np.zeros(M),self.peak,9)
        self.base=self.constraints(self.points)

    def constraints(self,points):
        z=lambda r,c:csr_matrix((r,c))
        nv,d=self.nv,self.d
        rows=[]
        rhs=[]
        for p in points:
            slope=1/(1-p)**2
            rows.append(hstack([z(M,nv+d),diags(slope),-eye(M),z(M,M+1)]))
            rhs.extend((p/(1-p))**2)
        return vstack(rows,format='csr'),np.asarray(rhs)

    def primal_gap(self,k,sol):
        weights=[F(v,WEIGHT) for v in partition(sol[:self.nv],WEIGHT)]
        row=self.vertices[0].row
        z=[sum(w*v.background[j] for w,v in zip(weights,self.vertices,strict=True)) for j in range(M)]
        offset=self.nv
        for g,cols in enumerate(row['columns']):
            if not self.keep[g]:
                continue
            mass=sum(w*v.mass[g] for w,v in zip(weights,self.vertices,strict=True))
            block=np.maximum(0.,sol[offset:offset+len(cols)])
            local=partition(block,WEIGHT) if block.sum() else [WEIGHT]+[0]*(len(cols)-1)
            offset+=len(cols)
            for c,num in zip(cols,local,strict=True):
                amount=mass*num/WEIGHT
                z[c]+=amount
                z[c+1]+=amount
        assert offset==self.nv+self.d
        chord=sum(w*v.cost[k-1] for w,v in zip(weights,self.vertices,strict=True))
        return chord-tail_costs(z)[k-1]

    def propose(self,k,budget,repair=False,*,tolerance=LIMIT):
        cost=np.zeros(self.n)
        cost[:self.nv]=[-float(v.cost[k-1]) for v in self.vertices]
        cost[-M-1]=1
        cost[-M:]=1/k
        cuts,rhs=self.base
        best=None
        points=list(self.points)
        for iteration in range(12 if repair else 4):
            if budget['lp']>=budget['max_lp'] or process_time()-budget['start']>=budget['cpu_cap']:
                return None
            result=linprog(cost,A_eq=self.eq,b_eq=self.rhs,A_ub=vstack([self.hinge,cuts],format='csr'),
                           b_ub=np.r_[np.zeros(M),rhs],bounds=self.bounds,method='highs')
            budget['lp']+=1
            if not result.success:
                raise RuntimeError(result.message)
            hit=np.clip(result.x[self.nv+self.d:self.nv+self.d+M],0,self.peak)
            w=partition(-result.ineqlin.marginals[:M],k*WEIGHT,WEIGHT)
            t=np.rint(POINT*hit).astype(int).tolist()
            cap=dual_cap(self.vertices,k,w,t)
            if repair:
                alpha=np.maximum(0.,-result.ineqlin.marginals[M:].reshape(-1,M))
                gradients=1/(1-np.asarray(points))**2
                mean=np.divide((alpha*gradients).sum(axis=0),alpha.sum(axis=0),
                               out=1/(1-hit)**2,where=alpha.sum(axis=0)>1e-12)
                equivalent=np.rint(POINT*np.clip(1-1/np.sqrt(mean),0,1-1/POINT)).astype(int).tolist()
                stronger=dual_cap(self.vertices,k,w,equivalent)
                if stronger<cap:
                    cap,t=stronger,equivalent
            if best is None or cap<best['cap']:
                best=dict(cap=cap,w=w,t=t)
            if cap<=tolerance:
                break
            # Even the actual feasible comparator found in this relaxed LP can
            # sometimes disqualify the chord test; refinement is bounded.
            if repair:
                lower=self.primal_gap(k,result.x)
                if ceil_units(lower)>tolerance+1:
                    best['primal_lower']=int(lower*10**12)
                    break
            points.append(hit)
            new,offset=self.constraints([hit])
            cuts=vstack([cuts,new],format='csr')
            rhs=np.r_[rhs,offset]
        return best


def triangles(a,b,l,h):
    if l==0:
        return [[(a,l),(a,h),(b,h)]]
    return [[(a,l),(b,l),(b,h)],[(a,l),(a,h),(b,h)]]


def run(path):
    row,loc,x=inputs()
    budget=dict(lp=0,start=process_time(),max_lp=20000,cpu_cap=300)
    vertices={}
    cells=[]
    pending=[]
    knots=sorted(x)
    def vertex(s,beta):
        if (s,beta) not in vertices:
            vertices[s,beta]=Vertex(row,loc,s,x[s],beta)
        return vertices[s,beta]
    def check(a,b,l,h,depth):
        block=[]
        for tri in triangles(a,b,l,h):
            solver=Simplex([vertex(*p) for p in tri])
            proof=[]
            for k in range(1,M+1):
                d=solver.propose(k,budget)
                if d is None or d['cap']>LIMIT:
                    break
                proof.append(d)
            if len(proof)<M:
                if d is not None and depth<8:
                    mid=(l+h)/2
                    check(a,b,l,mid,depth+1)
                    check(a,b,mid,h,depth+1)
                else:
                    pending.append([a,b,str(l),str(h),k,d['cap'] if d else None])
                return
            block.append(proof)
        cells.append(dict(a=a,b=b,lo=str(l),hi=str(h),triangles=block))
    for a,b in zip(knots,knots[1:]):
        check(a,b,F(0),F(1),0)
    out=dict(cells=cells,pending=pending,lp=budget['lp'],seconds=process_time()-budget['start'])
    write(path,out)
    print('certified slabs',len(cells),'triangles',sum(len(v['triangles']) for v in cells),
          'undecided slabs',len(pending),'LPs',out['lp'],'CPU',round(out['seconds'],3),flush=True)


def repair(path):
    row,loc,x=inputs()
    first=read(OUTPUT.name)
    budget=dict(lp=0,start=process_time(),max_lp=1000,cpu_cap=120)
    cells=[]
    pending=[]
    for a,b,left,right,_,_ in first['pending']:
        l,h=F(left),F(right)
        block=[]
        for tri in triangles(a,b,l,h):
            solver=Simplex([Vertex(row,loc,s,x[s],beta) for s,beta in tri])
            proof=[]
            for k in range(1,M+1):
                d=solver.propose(k,budget,True)
                if d is None or d['cap']>LIMIT:
                    break
                proof.append(d)
            if len(proof)<M:
                pending.append([a,b,left,right,k,d])
                break
            block.append(proof)
        else:
            cells.append(dict(a=a,b=b,lo=left,hi=right,triangles=block))
    out=dict(cells=cells,pending=pending,lp=budget['lp'],seconds=process_time()-budget['start'])
    write(path,out)
    print('additional slabs',len(cells),'undecided',len(pending),'LPs',out['lp'],'CPU',round(out['seconds'],3))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path)
    parser.add_argument('--repair',action='store_true')
    args=parser.parse_args()
    if args.repair:
        repair(args.out or HERE/'simplex-39-refined.json.gz')
    else:
        run(args.out or OUTPUT)
