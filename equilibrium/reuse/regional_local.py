"""Use the two conditional pressure LPs' own duals to test every possible region."""
import csv
from fractions import Fraction as F
from itertools import combinations, product
from math import floor
from time import process_time

from compromise_verify import POINT, UNIT, WEIGHT
from pair_transfer import Independent, N, Plenum
from pressure_gap import HERE, read
from read_one import LIMIT, MENU, condition
from read_one_study import write
from regional_calibrate import competitors, witnesses
from regional_holdout import sources, tiles
from regional_rocks import fields
from regional_study import assemblies
from regional_verify import realized, state_at


def lines(row,loc,ref,field):
    """For each possible left-endpoint column, return the conditional plane cost above optimum."""
    s,k=F(ref['s']),ref['k']
    q=row['mass'][loc[0]]
    model=state_at(row,loc,s,field)
    sub,mass,bg=model
    original_mass=state_at(row,loc,0,field)[1]
    hits=sorted(realized(model,ref['x']),reverse=True)
    cost=sum(y/(2-y) for y in hits[:k])/k
    assert sum(ref['z'])==k*WEIGHT and max(ref['z'])<=WEIGHT and min(ref['z'])>=0
    derivative=[]
    intercept=F(0)
    for z,n in zip(ref['z'],ref['t'],strict=True):
        h=F(n,POINT)
        assert 0<=h<1
        weight=F(z,k*WEIGHT)
        derivative.append(2*weight/(2-h)**2)
        intercept-=weight*(h/(2-h))**2
    price=[[derivative[c]+derivative[c+1] for c in cols] for cols in sub['columns']]
    free=intercept+sum(p*b for p,b in zip(derivative,bg,strict=True))
    free+=sum(m*min(p) for m,p in zip(mass,price,strict=True))-cost
    assert free<=0
    return [[free+m*(1-s/q)*(v-min(p)) for v in p] for m,p in zip(original_mass,price,strict=True)]


def mix_value(a,b,w):
    return min(y+w*(x-y) for x,y in zip(a,b,strict=True))


def best_mix(a,b):
    """Maximize a concave lower envelope of at most three lines on [0,1]."""
    weights={F(0),F(1)}
    for i,j in combinations(range(len(a)),2):
        slope=(a[i]-b[i])-(a[j]-b[j])
        if slope:
            crossing=(b[j]-b[i])/slope
            if 0<crossing<1:
                weights.add(crossing)
    return max((mix_value(a,b,w),w) for w in sorted(weights))


def classify(row,loc,refs,raw):
    positions=sorted({F(r['s']) for r in refs})
    assert len(positions)==2 and positions[0]==0
    pairs=list(product([i for i,r in enumerate(refs) if F(r['s'])==0],
                       [i for i,r in enumerate(refs) if F(r['s'])==positions[1]]))
    planes={name:[lines(row,loc,r,v) for r in refs] for name,v in raw.items()}
    digital=planes['digital']
    results={}
    for g,cols in enumerate(condition(row,loc,0)['columns']):
        if not row['mass'][g] or len(cols)<2:
            continue
        value,w,i,j=max((*best_mix(digital[i][g],digital[j][g]),i,j) for i,j in pairs)
        levels={name:max(0,floor(UNIT*mix_value(pr[i][g],pr[j][g],w))) for name,pr in planes.items()}
        assert levels['digital']==max(0,floor(value*UNIT))
        results[g]=dict(pair=[i,j],weight=str(w),bounds=levels)
    return results


def schedule(idx,q,source_cuts):
    uniform=[(F(0),2),(F(q,2),2)]
    if idx==61:
        uniform.append((F(q,2),1))
    matched=sorted({(F(c['s']),c['k']) for c in source_cuts})
    return matched,uniform


def run():
    start=process_time()
    models=sources()
    matched={(v['face'],v['tile'],v['read']):v['comparators']
             for v in read('regional-calibration-witnesses.json.gz')}
    with (HERE/'regional-calibrated.csv').open() as f:
        calibrated={(r['face'],int(r['tile']),int(r['read'])):r for r in csv.DictReader(f)}
    budget=dict(lp=0)
    stored=[]
    counts=[]
    engines={'head':Independent(N),'flow':Plenum()}
    def process(site,face,idx,sha,row,raw):
        for key,src,predicted,cuts,_ in models:
            read_idx=key[-1]
            loc=MENU[read_idx]
            q=row['mass'][loc[0]]
            old,native=schedule(read_idx,q,cuts)
            dest=(face,idx,read_idx)
            for arm,positions in [('matched',old),('uniform',native)]:
                if site=='Herten' and arm=='matched':
                    recs=matched[dest]
                else:
                    request=[dict(s=s,k=k) for s,k in positions]
                    ans=competitors(row,loc,request,budget)
                    recs=witnesses(face,idx,read_idx,ans)['comparators']
                bounds=classify(row,loc,recs,raw)
                positive=[g for g,res in bounds.items() if min(res['bounds'].values())>LIMIT]
                stored.append(dict(site=site,face=face,tile=idx,read=read_idx,arm=arm,
                                   comparators=None if site=='Herten' and arm=='matched' else recs,
                                   results=bounds))
                current=calibrated[dest] if site=='Herten' else {}
                counts.append(dict(site=site,face=face,tile=idx,sha256=sha,read=read_idx,arm=arm,
                                   source_region=predicted,source_positive=current.get('necessity',''),
                                   source_region_lower=min(bounds[predicted]['bounds'].values()),
                                   source_region_certified=int(predicted in positive),
                                   regions=' '.join(map(str,positive)),number=len(positive)))
    source_row=models[0][1]
    process('Descalvado','section3.vti','13/172','',source_row,assemblies(models[0][0],source_row))
    for face,idx,rank,_,_,sha,a in tiles():
        row,raw=fields(engines,a)
        process('Herten',face,idx,sha,row,raw)
        if rank==27:
            print(face,budget['lp'],round(process_time()-start,2),flush=True)
        assert budget['lp']<=1000 and process_time()-start<=450
    assert len(counts)==676 and budget['lp']==850
    with (HERE/'regional-local.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(counts[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(counts)
    write(HERE/'regional-local.json.gz',dict(rows=stored,lp=budget['lp'],solves=338,cpu=process_time()-start))


if __name__=='__main__':
    run()
