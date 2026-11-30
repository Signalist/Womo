"""Aggregate separate finite-cohort comparisons and conditional calibration costs."""
import json
from math import ceil
import numpy as np
from service import HERE,write

def load(name):
    return json.loads((HERE/(name+'.json')).read_text())

def calibration(rows,arms):
    out = {}
    for i,arm in enumerate(arms):
        costs,online,cold,reuse,member,nominal = [],[],[],[],0,0
        for r in rows:
            if i<2:
                fixed = r['startup_s']+r['direct_calibration_s']
                thresholds = np.zeros(5)
            else:
                fixed = r['startup_s']+r['library_s']+r['setup'][arm]['signatures_s']
                thresholds = np.array(r['setup'][arm]['thresholds_s'])
            costs.append(fixed+sum(thresholds))
            for g,t,idx,yes,sec,n,path,sig in r['records']:
                if i!=idx:
                    continue
                online.append(sec)
                cold.append(fixed+thresholds[t]+sec)
                reuse.append((fixed+sum(thresholds))/40+sec)
                member += len(path)
                nominal += n
        out[arm] = dict(n=len(online),member=member,nominal=nominal,cold_ms=1000*float(np.mean(cold)),
                        reused_ms=1000*float(np.mean(reuse)),online_ms=1000*float(np.mean(online)),
                        five_threshold_setup_ms=1000*float(np.mean(costs)))
    return out

def main():
    service,noise,strips = load('service'),load('precision'),load('strips')
    result = {}
    for core in ('berea','bei'):
        arms = calibration([r for r in service['rows'] if r['core']==core],service['arms'])
        selected = arms['selected']
        for key in ('edge_first','corner_first'):
            other = arms[key]
            difference = other['online_ms']-selected['online_ms']
            extra = selected['five_threshold_setup_ms']-other['five_threshold_setup_ms']
            other['estimated_break_even_requests'] = max(1,ceil(extra/difference)) if difference>0 else None
        sensitivity = {}
        for arm in ('historical','selected'):
            rows = [r for r in noise['rows'] if r['core']==core and r['arm']==arm]
            radii = [r['verdict_radius'] for r in rows if r['verdict_radius'] is not None]
            sensitivity[arm] = dict(member=[sum(sum(r['worst_lengths'][i]) for r in rows) for i in range(5)],
                ambiguous=[sum(max(r['worst_lengths'][i])>0 for r in rows) for i in range(5)],
                nonconstant=len(radii),median_first_opposite_code_radius=float(np.median(radii)))
        panels = {}
        src = [r for r in strips['rows'] if r['core']==core]
        for key,indices in [('operating',range(3)),('sensitivity',range(3,9))]+[(str(t),[i]) for i,t in enumerate(strips['thresholds'])]:
            stats = {}
            for arm in strips['arms']:
                runs = [r['runs'][i][arm] for r in src for i in indices]
                stats[arm] = dict(n=len(runs),accept=sum(r['yes'] for r in runs),solves=sum(len(r['path']) for r in runs),
                    online_s=sum(r['online_s'] for r in runs),nominal_stop=sum(len(r['path'])==1 for r in runs))
            pairs = [(r['runs'][i]['regional'],r['runs'][i]['ordered']) for r in src for i in indices]
            affected = sum(any(len(r['runs'][i]['ordered']['path'])<len(r['runs'][i]['regional']['path'])
                               for i in indices) for r in src)
            panels[key]=dict(arms=stats,affected_sections=affected,changed=sum(len(a['path'])!=len(b['path']) for a,b in pairs))
        result[core] = dict(service=arms,noise=sensitivity,strip=panels)
    write('statistics.json',dict(cores=result,strip_setup_s=strips['setup_s'],instrumented_replays=len(noise['replays']),
                                 noise_nominal=noise['nominal'],noise_member=noise['member']))
    for core,r in result.items():
        print(core,'fresh service',[(k,v['member'],round(v['cold_ms'],2),round(v['reused_ms'],2)) for k,v in r['service'].items()])
        print('robust',r['noise'])
        for panel in ('operating','sensitivity'):
            p=r['strip'][panel]
            print(panel,p['changed'],[(arm,z['solves'],round(z['online_s'],2)) for arm,z in p['arms'].items()])

if __name__=='__main__':
    main()
