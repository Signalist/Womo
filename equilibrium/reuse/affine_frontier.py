"""Direct classical simplex pricing on the last borderline global affine rule."""
from fractions import Fraction as F
from time import process_time

from absolute import shares
from affine_panel_check import parents
from affine_transfer import cases
from pressure_gap import HERE,read
from read_one import LIMIT,MENU,condition
from read_one_study import write
from simplex_cover import Simplex,Vertex,triangles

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


def run():
    row,loc,ends,knots,_=inputs()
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
    write(OUT,dict(cells=cells,pending=pending,lp=budget['lp'],seconds=process_time()-budget['start']))
    print('valid slabs',len(cells),'pending',len(pending),'LPs',budget['lp'],'CPU',round(process_time()-budget['start'],3))


if __name__=='__main__':
    run()
