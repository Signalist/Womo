"""Direct classical LP for a region restricted to affine allocation at two replies."""
import csv
from fractions import Fraction as F
from math import ceil
from time import process_time

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import block_diag, csr_matrix, diags, eye, hstack, vstack

from compromise import Program, partition
from compromise_verify import ALLOCATION, M, POINT, Q, UNIT, WEIGHT
from delivery_pump import dual_lower
from pair_transfer import Independent, N, Plenum
from pressure_gap import HERE, read
from read_one import LIMIT, MENU, condition
from read_one_study import write
from regional_holdout import sources, tiles
from regional_local_check import subsets
from regional_rocks import fields
from regional_study import assemblies
from regional_verify import lower, realized, state_at


def pad(block,left,width):
    right=width-left-block.shape[1]
    return hstack((csr_matrix((block.shape[0],left)),block,csr_matrix((block.shape[0],right))),format='csr')


class Node:
    def __init__(self,row,loc,s,records):
        actual=condition(row,loc,s)
        template=Program(condition(row,loc,round(s)))
        self.indices=np.flatnonzero(template.keep)
        self.refs=records
        self.columns=actual['columns']
        self.s=s
        self.n=template.inc.shape[1]
        self.width=self.n+M+len(records)*(M+1)
        self.eq=pad(template.groups,0,self.width)
        self.mass=np.asarray(actual['mass'],dtype=float)[template.keep]/Q
        bg=np.asarray(actual['background'],dtype=float)/Q
        self.anchors=np.linspace(template.lo,template.hi,33)
        self.slopes=2/(2-self.anchors)**2
        self.inc=template.inc
        self.bg=bg
        epigraph=hstack((vstack([diags(slope)@self.inc for slope in self.slopes]),-vstack([eye(M)]*len(self.anchors))))
        blocks=[pad(epigraph,0,self.width)]
        rhs=list(((self.anchors/(2-self.anchors))**2-self.slopes*bg).ravel())
        self.bound=[(0,None)]*self.width
        self.cost_row=[]
        self.hinge_row=[]
        for i,ref in enumerate(records):
            k=ref['k']
            pos=self.n+M+i*(M+1)
            self.bound[pos]=(None,None)
            self.hinge_row.append(len(rhs))
            blocks.append(pad(eye(M),self.n,self.width)+pad(hstack((-np.ones((M,1)),-eye(M))),pos,self.width))
            rhs.extend([0.]*M)
            self.cost_row.append(len(rhs))
            blocks.append(pad(csr_matrix([[1.,*([1/k]*M)]]),pos,self.width))
            ys=sorted(realized(state_at(row,loc,s,None),ref['x']),reverse=True)
            rhs.append(float(sum(h/(2-h) for h in ys[:k])/k))
        self.ineq=vstack(blocks,format='csr')
        self.rhs=rhs

    def cuts(self,sol,dual):
        marginal=dual[:self.anchors.size].reshape(self.anchors.shape)
        hits=self.bg+self.inc@sol[:self.n]
        slope=np.divide((marginal*self.slopes).sum(axis=0),marginal.sum(axis=0),
                        out=2/(2-hits)**2,where=marginal.sum(axis=0)>1e-12)
        anchors=np.rint(POINT*np.clip(2-np.sqrt(2/slope),0,1-1/POINT)).astype(int).tolist()
        out=[]
        for i,ref in enumerate(self.refs):
            weight=dual[self.cost_row[i]]
            if weight<=1e-12:
                continue
            vec=dual[self.hinge_row[i]:self.hinge_row[i]+M]
            z=partition(vec,ref['k']*WEIGHT,WEIGHT)
            out.append((weight,dict(s=str(self.s),k=ref['k'],t=anchors,z=z)))
        return out


def simplex(block):
    a=np.maximum(block,0)
    return partition(a if a.sum() else np.ones(len(a)),ALLOCATION)


def solve(row,loc,g,refs):
    times=sorted({F(r['s']) for r in refs})
    assert len(times)==2 and times[0]==0
    v=F(times[1],row['mass'][loc[0]])
    assert 0<v<1
    nodes=[Node(row,loc,s,[r for r in refs if F(r['s'])==s]) for s in times]
    a,b=nodes
    eq=block_diag((a.eq,b.eq),format='csr')
    ub=block_diag((a.ineq,b.ineq),format='csr')
    price=np.zeros(ub.shape[0])
    price[a.cost_row]=-1
    price[len(a.rhs)+np.array(b.cost_row)]=-1
    first=sum(len(a.columns[j]) for j in a.indices if j<g)
    d=len(a.columns[g])
    couple=pad((1-float(v))*eye(d),first,eq.shape[1])-pad(eye(d),a.width+first,eq.shape[1])
    ub=hstack((vstack((ub,couple)),np.r_[price,np.zeros(d)][:,None]),format='csr')
    obj=np.r_[np.zeros(eq.shape[1]),1]
    sol=linprog(obj,A_eq=pad(eq,0,len(obj)),b_eq=np.r_[a.mass,b.mass],A_ub=ub,b_ub=[*a.rhs,*b.rhs,*([0.]*d)],
                bounds=a.bound+b.bound+[(None,None)],method='highs',
                options={'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9})
    if not sol.success:
        raise RuntimeError(sol.message)
    dual=np.maximum(0,-sol.ineqlin.marginals)
    planes=a.cuts(sol.x,dual)+b.cuts(sol.x[a.width:],dual[len(a.rhs):])
    weights=partition([w for w,_ in planes],WEIGHT)
    cuts=[dict(p,w=w) for w,(_,p) in zip(weights,planes,strict=True) if w]
    props=[[],[]]
    pos=0
    for j,cols in enumerate(a.columns):
        length=len(cols)
        if j in a.indices:
            x=sol.x[pos:pos+length]
            z=sol.x[a.width+pos:a.width+pos+length]
            props[0].append(simplex(x))
            props[1].append(simplex(z-(1-float(v))*x if j==g else z))
            pos+=length
        else:
            props[0].append(simplex(np.ones(length)))
            props[1].append(props[0][-1])
    return dict(cuts=cuts,props=props)


def charges(row,loc,g,saved,refs,raw):
    by_key={(F(r['s']),r['k']):r for r in refs}
    cuts=[]
    for p in saved['cuts']:
        src=by_key[F(p['s']),p['k']]
        cuts+=subsets(dict(p,x=src['x']),F(p['w'],WEIGHT))
    q=row['mass'][loc[0]]
    s=max(k[0] for k in by_key)
    v=F(s,q)
    policy={}
    for t in (F(0),s):
        sub=condition(row,loc,t)
        values=[]
        for j,(p0,p1) in enumerate(zip(*saved['props'],strict=True)):
            assert sum(p0)==sum(p1)==ALLOCATION and min(p0+p1)>=0
            if t==0:
                values.extend(x*sub['mass'][j] for x in p0)
            elif j==g:
                end_mass=0 if j==loc[0] else row['mass'][j]
                values.extend((1-v)*row['mass'][j]*x+v*end_mass*y for x,y in zip(p0,p1,strict=True))
            else:
                values.extend(x*sub['mass'][j] for x in p1)
        policy[t]=values
    bounds={}
    for name,field in raw.items():
        lo=lower(row,loc,cuts,field,g,'affine')
        hi=0
        for (t,k),ref in by_key.items():
            model=state_at(row,loc,t,field)
            ys=sorted(realized(model,policy[t]),reverse=True)
            val=sum(h/(2-h) for h in ys[:k])/k
            hi=max(hi,ceil(UNIT*val)-dual_lower(*model,k,ref))
        assert lo<=hi
        bounds[name]=[lo,hi]
    return bounds


def run():
    start=process_time()
    source=sources()
    cases={(r['site'],r['face'],str(r['tile']),r['read'],r['arm']):r for r in read('regional-local.json.gz')['rows']}
    matched={(r['face'],str(r['tile']),r['read']):r['comparators'] for r in read('regional-calibration-witnesses.json.gz')}
    data,summary=[],[]
    solve_cpu=0.
    def evaluate(site,face,idx,sha,row,raw):
        nonlocal solve_cpu
        for key,_,candidate,_,_ in source:
            rid=key[-1]
            loc=MENU[rid]
            for arm in ('matched','uniform'):
                prior=cases[site,face,str(idx),rid,arm]
                refs=prior['comparators'] or matched[face,str(idx),rid]
                for g in sorted({candidate,loc[0]}):
                    for mode in (('all','two') if rid==61 else ('all',)):
                        chosen=refs if mode=='all' else [r for r in refs if r['k']==(2 if F(r['s'])==0 else 1)]
                        assert len(chosen)>=2
                        before=process_time()
                        saved=solve(row,loc,g,chosen)
                        solve_cpu+=process_time()-before
                        b=charges(row,loc,g,saved,chosen,raw)
                        lo=min(v[0] for v in b.values())
                        hi=max(v[1] for v in b.values())
                        status='necessary' if lo>LIMIT else 'pair feasible' if hi<=LIMIT else 'unresolved'
                        ident=dict(site=site,face=face,tile=idx,sha256=sha,read=rid,arm=arm,group=g,mode=mode)
                        data.append(dict(**ident,**saved,bounds=b))
                        summary.append(dict(**ident,conditional_lps=len(chosen),joint_lps=1,lower=lo,upper=hi,status=status))
    src=source[0][1]
    evaluate('Descalvado','section3.vti','13/172','',src,assemblies(source[0][0],src))
    engines={'head':Independent(N),'flow':Plenum()}
    for face,idx,rank,_,_,sha,mat in tiles():
        row,raw=fields(engines,mat)
        evaluate('Herten',face,idx,sha,row,raw)
        if rank==27:
            print(face,len(data),round(process_time()-start,2),flush=True)
        assert len(data)<=1500 and process_time()-start<=500
    with (HERE/'regional-joint-pair.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(summary[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(summary)
    write(HERE/'regional-joint-pair.json.gz',dict(rows=data,joint_lps=len(data),solves=338,
                                                lp_cpu=solve_cpu,cpu=process_time()-start))


if __name__=='__main__':
    run()
