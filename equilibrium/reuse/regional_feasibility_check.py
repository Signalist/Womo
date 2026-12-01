"""Rebuild both sides of every Herten classification and emit the case table."""
import csv
from fractions import Fraction as F
from time import process_time

from compromise_verify import WEIGHT
from pair_transfer import Independent, N, Plenum
from pressure_gap import HERE, read
from read_one import LIMIT, MENU
from regional_holdout import tiles
from regional_local_check import subsets
from regional_rocks import fields
from regional_summary import check_rule
from regional_verify import lower, responding


def key(row):
    return row['face'], int(row['tile']), int(row['read'])


def challenges():
    out = {}
    for archive in ('regional-holdout','regional-calibrated'):
        for item in read(archive+'.json.gz')['oracle']:
            values = item.get('bounds',{}).get('21',{}).get('affine',{})
            if values and min(values.values())>LIMIT:
                out[key(item)] = item['result']['cuts'], values
    refs = {key(r):{(F(c['s']), c['k']):c for c in r['comparators']}
            for r in read('regional-calibration-witnesses.json.gz')}
    for item in read('regional-joint-pair.json.gz')['rows']:
        if (item['site'],item['group'],item['arm'],item['mode'])!=('Herten',21,'matched','all'):
            continue
        values = {n:b[0] for n,b in item['bounds'].items()}
        if min(values.values())<=LIMIT:
            continue
        cuts = []
        for plane in item['cuts']:
            ref = refs[key(item)][F(plane['s']),plane['k']]
            cuts.extend(subsets(dict(plane,x=ref['x']), F(plane['w'],WEIGHT)))
        out[key(item)] = cuts, values
    return out


def main():
    begin = process_time()
    dataset = read('regional-feasibility.json.gz')
    with (HERE/'regional-feasibility-cohort.csv').open() as stream:
        cohort = list(csv.DictReader(stream))
    assert [item['case'] for item in dataset['rows']]==cohort
    excluded = challenges()
    assert set(excluded)==set(map(key,cohort))
    table = []
    engines = {'head':Independent(N), 'flow':Plenum()}
    for face, tile, rank, y, x, sha, material in tiles():
        items = [item for item in dataset['rows'] if key(item['case'])[:2]==(face,tile)]
        if not items:
            continue
        row, raw = fields(engines, material)
        for item in items:
            case = item['case']
            assert case['sha256']==sha and (rank,y,x)==tuple(int(case[n]) for n in ('rank','y','x'))
            loc = MENU[int(case['read'])]
            cuts, expected = excluded[key(case)]
            levels = {n:lower(row,loc,cuts,v,21,'affine') for n,v in raw.items()}
            assert levels==expected and min(levels.values())>LIMIT
            result = dict(face=face,tile=tile,read=case['read'],sha256=sha,status=item['status'],
                          affine_lower=min(levels.values()),common_upper='',free_lower='',nonlinear='',lp=item['lp'])
            if item['status'] in ('region alone','joint policy'):
                rule = item['rule']
                cap = check_rule(row,loc,rule,raw)
                _, bent = responding(row,loc,rule)
                assert cap<=LIMIT and 21 in bent
                if item['status']=='region alone':
                    assert bent==[21]
                result.update(common_upper=cap,nonlinear=' '.join(map(str,bent)))
            elif item['status']=='unrestricted failure':
                free = {n:lower(row,loc,item['cuts'],v,[],'fixed') for n,v in raw.items()}
                assert free==item['lower'] and min(free.values())>LIMIT
                result.update(free_lower=min(free.values()))
            else:
                assert item['status']=='unresolved'
            table.append(result)
    assert len(table)==50
    with (HERE/'regional-feasibility.csv').open('w') as stream:
        writer = csv.DictWriter(stream,fieldnames=list(table[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(table)
    print('Verified',len(table),'records, CPU',round(process_time()-begin,2))


if __name__=='__main__':
    main()
