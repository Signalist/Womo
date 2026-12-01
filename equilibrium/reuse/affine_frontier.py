"""Direct classical simplex pricing on the last borderline global affine rule."""
import argparse
from fractions import Fraction as F
from time import process_time

import numpy as np

from absolute import shares,tail_costs
from compromise import Program,partition
from compromise_verify import ALLOCATION, POINT, Q, WEIGHT
from continuum import ceil_units
from local import M,support
from affine_panel_check import parents
from affine_transfer import cases
from pressure_gap import HERE,read
from read_one import LIMIT,MENU,condition
from read_one_study import write
from simplex_cover import Simplex,Vertex,triangles,dual_cap

OUT=HERE/'affine-frontier.json.gz'


def inputs():
    row=next(row for p,n,i,j,row in cases() if (p,i,j)==('reservoir','80',59))
    loc=MENU[59]
    q=row['mass'][loc[0]]
    x=next(r['endpoints'] for r in read('affine-positive.json.gz') if r['index']=='80')
    ends=[shares(condition(row,loc,s),a) for s,a in zip((0,q),x,strict=True)]
    _,proof=parents()['reservoir','Upper Ness','80']
    knots=sorted(map(int,proof['59']['refs']))
    return row,loc,ends,knots,x


def choose(row,loc,knots,fit):
    q=row['mass'][loc[0]]
    other=next(r['endpoints'] for r in read('affine-panel-strong.json.gz') if (r['index'],r['idx'])==('80',59))
    subs=[condition(row,loc,s) for s in (0,q)]
    lowers={}
    anchors={}
    start=process_time()
    for s in knots:
        sub=condition(row,loc,s)
        program=Program(sub)
        # Price the supporting plane directly to retain its signed lower bound.
        anchors[s]=[]
        lowers[s]=[]
        for k in range(1,M+1):
            ref,_=program.solve(np.array([k]),None,48,inverse_contrast=1)
            w=[F(v,k*WEIGHT) for v in ref['z']]
            u=[F(n,POINT) for n in ref['t']]
            slopes=[v/(1-z)**2 for v,z in zip(w,u,strict=True)]
            offset=-sum(v*(z/(1-z))**2 for v,z in zip(w,u,strict=True))
            lower=offset+support(sub['mass'],sub['background'],slopes,sub['columns'])/Q
            lowers[s].append(lower)
            anchors[s].append((ref['z'],ref['t']))
    best=None
    for i in range(17):
        ends=[]
        for sub,a,b in zip(subs,fit,other,strict=True):
            entries=np.array(a)*(16-i)+np.array(b)*i
            x=[]
            offset=0
            for m,cols in zip(sub['mass'],sub['columns'],strict=True):
                x.extend(partition(entries[offset:offset+len(cols)],m*ALLOCATION))
                offset+=len(cols)
            ends.append(x)
        ys=[shares(sub,x) for sub,x in zip(subs,ends,strict=True)]
        cap=0
        for s in knots:
            f=F(s,q)
            vals=tail_costs([(1-f)*u+f*v for u,v in zip(*ys,strict=True)])
            cap=max(cap,ceil_units(max(u-v for u,v in zip(vals,lowers[s],strict=True))))
        if best is None or cap<best[0]:
            best=(cap,i,ends,ys)
    assert len(knots)*M<=1500
    return best,anchors,process_time()-start


def run(repair=False):
    row,loc,ends,knots,x=inputs()
    extra={}
    if repair:
        (cap,i,x,ends),anchors,seconds=choose(row,loc,knots,x)
        extra=dict(endpoint_upper=cap,mix=i,endpoints=x,selection_lps=len(knots)*M,selection_seconds=seconds)
        print('selected',i,'/16 sampled upper',cap,'CPU',round(seconds,3),flush=True)
    q=row['mass'][loc[0]]
    vertices={}
    budget=dict(lp=0,start=process_time(),max_lp=20000,cpu_cap=300)
    cells=[]
    pending=[]
    def vertex(s,b):
        if (s,b) not in vertices:
            t=F(s,q)
            hits=[(1-t)*y+t*z for y,z in zip(*ends,strict=True)]
            vertices[s,b]=Vertex(row,loc,s,None,b,affine_hits=hits)
        return vertices[s,b]
    def check(a,b,l,h,depth):
        block=[]
        for tri in triangles(a,b,l,h):
            solver=Simplex([vertex(*p) for p in tri])
            proof=[]
            for k in range(1,34):
                d=None
                if repair:
                    center=(l+h)/2
                    for s in {a,b}&anchors.keys():
                        w,raw=anchors[s][k-1]
                        t=[round(center*z) for z in raw]
                        hcap=dual_cap(solver.vertices,k,w,t)
                        if hcap<=LIMIT:
                            d=dict(cap=hcap,w=w,t=t)
                            break
                if d is None:
                    d=solver.propose(k,budget,True)
                if d is None or d['cap']>LIMIT:
                    break
                proof.append(d)
            if len(proof)<33:
                if d is None or depth==14:
                    pending.append([a,b,str(l),str(h),k,d['cap'] if d else None])
                elif h-l<=F(1,16) and b-a>max(q//256,1) and (a+b)//2 not in (a,b):
                    m=(a+b)//2
                    check(a,m,l,h,depth+1)
                    check(m,b,l,h,depth+1)
                else:
                    c=(l+h)/2
                    check(a,b,l,c,depth+1)
                    check(a,b,c,h,depth+1)
                return
            block.append(proof)
        cells.append(dict(a=a,b=b,lo=str(l),hi=str(h),triangles=block))
    for a,b in zip(knots,knots[1:]):
        check(a,b,F(0),F(1),0)
    write(HERE/'affine-frontier-refined.json.gz' if repair else OUT,dict(cells=cells,pending=pending,lp=budget['lp'],seconds=process_time()-budget['start'],**extra))
    print('valid slabs',len(cells),'pending',len(pending),'LPs',budget['lp'],'CPU',round(process_time()-budget['start'],3))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repair',action='store_true')
    run(p.parse_args().repair)
