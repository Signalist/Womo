"""Independently reprice the rock policies, cardinality bounds and the paired aquifer rules."""
import csv
import sys
from time import process_time

from affine_transfer import cases
from pair_transfer import Independent, N, Plenum, sections
from pressure_gap import read
from read_one import LIMIT, MENU
from regional_rocks import core_data, fields
from regional_price import challengers
from regional_study import assemblies
from regional_verify import lower, responding, upper


def passes(rule):
    proof=rule and rule.get('proof')
    return bool(proof and max(proof['checked'].values())<=LIMIT)


def check_rule(row,loc,rule,raw,tails=(1,2)):
    checks={name:upper(row,loc,rule,v,tails) for name,v in raw.items()}
    assert checks==rule['proof']['checked']
    return max(checks.values())


def rocks():
    table=csv.writer(sys.stdout,lineterminator='\n')
    table.writerow(['rock','index','z','sha256','initial_common','final_common','fixed_lo_min',
                    'responsive_regions_min_lower','responsive_regions_min_upper','witness_regions',
                    'max_upper','disclosure_crossing'])
    for core in ('doddington','ketton','estaillades'):
        first=read(f'regional-{core}.json.gz')
        second=read(f'regional-sparse-{core}.json.gz')
        last=read('regional-last.json.gz') if core=='doddington' else None
        volume,digest=core_data(core)
        assert digest==first['sha256']
        engines={'head':Independent(N),'flow':Plenum()}
        for (i,z,sha,a),prior,d in zip(sections(volume),first['rows'],second['rows'],strict=True):
            assert i==prior['index']==d['index'] and z==prior['z'] and sha==prior['sha256']
            row,raw=fields(engines,a)
            loc=MENU[41]
            candidates=[]
            for t in prior['tests']+d['attempts']+d.get('refinements',[]):
                rule=t.get('rule')
                if t['tails']==[1,2] and passes(rule):
                    candidates.append(rule)
            if last and i==last['index']:
                candidates.extend(r for r in last['attempts'] if passes(r))
            assert candidates
            verified=[]
            for rule in candidates:
                changed,bent=responding(row,loc,rule)
                assert not bent
                verified.append((len(changed),check_rule(row,loc,rule,raw),changed))
            n,cap,changed=min(verified)
            bound=0
            if d['lo']>0:
                # All stored cardinality exclusions on this panel concern the zero-response class.
                assert d['lo']==1
                levels={k:lower(row,loc,d['cuts'],v,range(len(row['mass'])),'fixed') for k,v in raw.items()}
                assert all(x==d['lower'][k][0] for k,x in levels.items())
                bound=min(levels.values())
                assert bound>LIMIT
            assert d['lo']<=n
            table.writerow([core,i,z,sha,prior['status'],'shared affine passes',bound,d['lo'],n,
                            ' '.join(map(str,changed)),cap,0])


def aquifer():
    result=read('regional-aquifer.json.gz')
    neighbor=read('regional-neighbor.json.gz')
    archive=read('reveal-panel.json.gz')
    rows={tuple(i):r for *i,r in cases()}
    raw=assemblies(tuple(result['rows'][0]['case']),rows[tuple(result['rows'][0]['case'])])
    for item in result['rows']:
        key=tuple(item['case'])
        g=item['group']
        loc=MENU[key[-1]]
        row=rows[key]
        parent=next(d for d in archive if tuple(d[k] for k in ('panel','source','index','idx'))==key)
        for name,cuts in [('shared',challengers(key)),('top2',next(d['cuts'] for d in parent['results'] if d['tails']==[2]))]:
            vals={k:lower(row,loc,cuts,v,g,'affine') for k,v in raw.items()}
            assert vals==item['lower'][name]
        checked=[]
        for a in item['attempts']:
            for name in ('linear','balance'):
                rule=a.get(name)
                if passes(rule):
                    assert responding(row,loc,rule)[1]==[g]
                    checked.append(check_rule(row,loc,rule,raw))
        if key==tuple(neighbor['case']):
            for a in neighbor['attempts']:
                if passes(a.get('rule')):
                    assert responding(row,loc,a['rule'])[1]==[g]
                    checked.append(check_rule(row,loc,a['rule'],raw))
        assert checked and min(item['lower']['shared'].values())>LIMIT
        print('aquifer',key[-1],'only bend',g,'verified uppers',checked,file=sys.stderr)


if __name__=='__main__':
    start=process_time()
    rocks()
    aquifer()
    print('CPU',round(process_time()-start,2),file=sys.stderr)
