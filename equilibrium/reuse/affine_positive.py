"""Fit both endpoints to the archived sufficient interval inequalities."""
from fractions import Fraction as F
from time import process_time

from affine_panel_check import parents, upper
from affine_reply import synthesize
from before_read import prefixes, tangent
from before_read_verify import allocation_point
from continuum import concave_slopes
from fixed_geometry import nominal_field
from local import M
from pressure_gap import HERE
from read_one import LIMIT, MENU, state
from read_one_precision import native
from read_one_study import write
from reply_unrounded import Independent, N, Plenum, cases

OUT=HERE/'affine-positive.json.gz'
PENDING={('57',49),('80',59)}


def targets(row,loc,cert,proof):
    nodes={int(s):allocation_point(row,cert,loc,int(s),r) for s,r in proof['refs'].items()}
    values={s:[None]*M for s in nodes}
    for a,b,_ in proof['intervals']:
        ends=[nodes[a],nodes[b]]
        lower=[]
        for side,(_,_,duals) in enumerate(ends):
            pre=[prefixes(v[0],duals) for v in ends]
            profile=concave_slopes(pre[side])
            lower.append([tangent(profile,z) for z in pre])
        for k in range(M):
            side=min(range(2),key=lambda d:max(end[1][k]-lower[d][i][k] for i,end in enumerate(ends)))
            for i,s in enumerate((a,b)):
                value=lower[side][i][k]
                prev=values[s][k]
                values[s][k]=value if prev is None else min(prev,value)
    return [dict(s=s,beta='1',values=[float(v) for v in vs]) for s,vs in sorted(values.items())]


def run():
    start=process_time()
    results=[]
    parent=parents()
    for panel,source,i,mat,row,*_ in cases():
        if panel!='reservoir':
            continue
        for ident,idx in sorted(PENDING):
            if i!=ident:
                continue
            cert,locations=parent[panel,source,i]
            proof=locations[str(idx)]
            loc=MENU[idx]
            samples=targets(row,loc,cert,proof)
            ans=synthesize(row,loc,(),0,120,targets=samples)
            ends=ans['endpoints']
            caps={'digital':upper(row,loc,ends,cert,proof)}
            for name,engine in [('head',Independent(N)),('flow',Plenum())]:
                _,f=nominal_field(engine,mat)
                assert all(row[k]==state(f)[k] for k in ('mass','background'))
                caps[name]=upper(row,loc,ends,cert,proof,native(f,None))
            results.append(dict(index=i,location=idx,endpoints=ends,caps=caps,lp=ans['master_lps']))
    assert len(results)==2 and process_time()-start<90
    write(OUT,results)
    print([(r['index'],r['caps'],r['lp']) for r in results],'CPU',round(process_time()-start,3))


if __name__=='__main__':
    run()
