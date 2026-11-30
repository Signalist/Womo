"""Respect the specimen as the replication unit; aliases share the same physical trace."""
import json
import numpy as np
from panel import HERE,RADII,load

def main():
    p,d=load('predictions'),load('deployments')
    results={}
    for name in [i['id'] for i in load('images')]:
        rows=[r for r in p['rows'] if r['id']==name]
        runs=[r for r in d['rows'] if r['id']==name]
        variants={}
        for arm,idx in p['arms'].items():
            tasks=[t for r in rows for t in r['modes'][str(idx)]['tasks']]
            counts=[sum(sum(t['worst'][i]) for t in tasks) for i,_ in enumerate(RADII)]
            records=[v for r in runs for v in r['records'] if v[2]==idx]
            assert counts[2]==sum(len(v[6]) for v in records)
            setup=np.mean([r['calibration_s']+r['setup_s'][str(idx)] for r in runs])
            variants[arm]=dict(member=counts,paid_nominal=sum(v[4] for v in records),n=len(records),
              accepted=sum(v[3] for v in records),setup_ms=1000*float(setup),
              online_ms=1000*float(np.mean([v[7] for v in records])))
        results[name]=variants
    counts={a:[sum(r[a]['member'][i] for r in results.values()) for i,_ in enumerate(RADII)] for a in p['arms']}
    wins={a:sum(r['decision']['member'][2]<r[a]['member'][2] for r in results.values())
          for a in p['arms'] if a!='decision'}
    totals=dict(physical_replays=sum(len(r['records']) for r in d['rows']),
                physical_nominal=sum(v[4] for r in d['rows'] for v in r['records']),
                physical_member=sum(len(v[6]) for r in d['rows'] for v in r['records']),
                calibration_forecast=9*len(p['rows']),calibration_deploy=9*len(d['rows']),audit=24*len(d['rows']))
    (HERE/'statistics.json').write_text(json.dumps(dict(arms=p['arms'],rows=results,member=counts,
            strict_wins=wins,resources=totals),indent=1)+'\n')
    print(counts,wins,totals)
    for name,r in results.items():
        print(name,[r[a]['member'][2] for a in p['arms']])
if __name__=='__main__':
    main()
