"""Prospective pre-reply and observed-reply evaluation on two mapped aquifer sites."""
import argparse
from collections import Counter
import csv
import hashlib
import json
import sys
from time import perf_counter, process_time

import numpy as np

from aquifer_sources import windows
from before_read import Location
from fixed_geometry import MASK, buy, nominal_field
from local import M
from pressure_gap import HERE, read
from read_one import MENU, condition, fresh, label, policies, price, state
from read_one_pressure import queries
from read_one_study import LOCK, N, Independent, Plenum, local_result, write
from spe10 import pressure

OUTPUT = HERE/'aquifer-results.json.gz'


def analyze(raw, head, flux, budget, fixed):
    start = process_time()
    material = raw / np.sqrt(raw.min()*raw.max())
    nominal, field = nominal_field(head,material)
    other_nominal, other_field = nominal_field(flux,material)
    budget['flows'] += 2
    np.testing.assert_allclose(nominal,other_nominal,rtol=1e-7,atol=0)
    np.testing.assert_allclose(field,other_field,rtol=1e-6,atol=1e-10)
    row, other_row = state(field), state(other_field)
    assert all(row[k]==other_row[k] for k in ('mass','background'))
    first = process_time()
    truth = np.array([pressure(head,material*m)/nominal for m in MASK])
    budget['flows'] += M
    second = process_time()
    check = np.array([flux.pressure(material*m)/other_nominal for m in MASK])
    budget['flows'] += M
    third = process_time()
    np.testing.assert_allclose(truth,check,rtol=0,atol=1e-8)
    hit = np.sum((MASK<1)*field,axis=(1,2))
    upper = 1+hit
    assert np.all(truth <= upper+1e-8)
    physical = dict(head=truth.tolist(),flow=check.tolist(),nominal=[nominal,other_nominal],
                    primary_max=int(truth.argmax()),secondary_max=int(check.argmax()),
                    full=len(buy(upper,truth,1e-8,upper)), coarse=queries(row,truth))
    cert = fresh(row)
    budget['lp'] += M+1
    bounds,_ = price(row,cert)
    proof = dict(row=row,coarse=cert,bounds=bounds,physical=physical,selections={},reads={},guarantees={})
    physical['priced'] = physical['fixed'] = physical['coarse']
    if label(bounds) == 'fail':
        choices = dict(**policies(row,cert['joint']), fixed=fixed)
        proof['selections'] = choices
        for idx in sorted({choices['priced'],choices['fixed']}):
            proof['guarantees'][str(idx)] = Location(row,cert,idx,budget).solve()
        for idx in sorted(set(choices.values())):
            result = local_result(row,cert,field,other_field,idx)
            budget['lp'] += (M+1)*int(result['refined'] is not None)
            proof['reads'][str(idx)] = result
        for method in ('priced','fixed'):
            idx = choices[method]
            result = proof['reads'][str(idx)]
            physical[method] = queries(condition(row,MENU[idx],result['value']),truth)
            if proof['guarantees'][str(idx)]['status']=='pass':
                assert label(result['bounds']) != 'fail'
    return proof,(first-start,second-first,third-second)


def run(smoke=False):
    start,wall = process_time(),perf_counter()
    budget = dict(start=start,lp=0,flows=0,lp_cap=64500,cpu_cap=1150)
    head,flux = Independent(N),Plenum()
    fixed = json.loads(LOCK.read_text())['location']
    output, times = [], np.zeros(3)
    sampled = set()
    for site,face,z,x,raw in windows():
        if smoke and site in sampled:
            continue
        sampled.add(site)
        record = dict(site=site,face=face,z=z,x=x,sha256=hashlib.sha256(raw.astype('<f8').tobytes()).hexdigest())
        if not np.all(np.isfinite(raw) & (raw>0)):
            record['missing'] = 'nonpositive or missing conductivity'
        elif budget['lp']+500>65000 or process_time()-start>1180:
            record['missing'] = 'numerical budget'
        else:
            proof,elapsed = analyze(raw,head,flux,budget,fixed)
            times += elapsed
            record.update(proof)
        output.append(record)
        if len(output)%10==0 or smoke:
            print(site,face,z,x, 'windows',len(output),'LPs',budget['lp'],'CPU',round(process_time()-start,2),flush=True)
    assert budget['flows']<=10000 and budget['lp']<=65000 and len(output)<=140
    if not smoke:
        write(OUTPUT,output)
    print(len(output),'windows, solves',budget['flows'],'LPs',budget['lp'],'CPU',round(process_time()-start,3),
          'wall',round(perf_counter()-wall,3),'nominal/head members/flow members CPU',times.tolist())


def summary():
    writer = csv.writer(sys.stdout,lineterminator='\n')
    writer.writerow(['site','face','z','x','coarse','priced_guarantee','fixed_guarantee','priced_read','fixed_read',
                     'largest_read','purchases_coarse','purchases_priced','purchases_fixed','purchases_full','worst_ratio',
                     'repeat_worst_within_1e8','largest_pressure_difference'])
    for r in read(OUTPUT.name):
        key = [r[k] for k in ('site','face','z','x')]
        if 'missing' in r:
            writer.writerow([*key,r['missing'],*['']*12])
            continue
        choices = r['selections']
        guaranteed = [r['guarantees'][str(choices[n])]['status'] for n in ('priced','fixed')] if choices else ['']*2
        measured = [label(r['reads'][str(choices[n])]['bounds']) for n in ('priced','fixed','largest')] if choices else ['']*3
        p = r['physical']
        a,b = np.array(p['head']),np.array(p['flow'])
        writer.writerow([*key,label(r['bounds']),*guaranteed,*measured,*(p[n] for n in ('coarse','priced','fixed','full')),
                         f'{max(a):.10f}',int(max(a)-a[p['secondary_max']]<=1e-8 and max(b)-b[p['primary_max']]<=1e-8),
                         f'{max(abs(a-b)):.4e}'])


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['smoke','run','summary'])
    mode=p.parse_args().mode
    if mode=='summary':
        summary()
    else:
        run(mode=='smoke')
