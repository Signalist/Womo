"""Independently classify each stored revealed-target pressure certificate."""
import csv
from time import process_time

from pressure_gap import HERE,read
from read_one import LIMIT,MENU,condition
from regional_disclosure import records
from regional_holdout import sources
from regional_price import Price
from regional_summary import check_rule
from regional_verify import responding


def main():
    start=process_time()
    saved=read('regional-disclosure.json.gz')
    table=[]
    for d,(key,row,raw,g,shared) in zip(saved['rows'],records(),strict=True):
        assert tuple(d['key'])==key and d['group']==g and d['shared_lower']==shared>LIMIT
        loc=MENU[key[-1]]
        pools={j:c for j,c in enumerate(condition(row,loc,0)['columns']) if j!=g and len(c)>1}
        entry=dict(site=key[0],record=key[1],read=key[-1],group=g,shared_lower=shared)
        statuses=[]
        for k,arm in enumerate(d['arms'],1):
            status=arm['status']
            statuses.append(status)
            prefix='maximum' if k==1 else 'top_two'
            entry[prefix]=status
            entry[prefix+'_upper']=''
            entry[prefix+'_lower']=''
            if status in ('named affine','global affine'):
                rule=arm['rule']
                cap=check_rule(row,loc,rule,raw,(k,))
                _,bent=responding(row,loc,rule)
                assert cap<=LIMIT and g not in bent and (status!='global affine' or not bent)
                entry[prefix+'_upper']=cap
            elif status=='named bend':
                cuts=arm['cuts']
                assert all(c['k']==k for c in cuts)
                levels={n:Price(row,loc,cuts,v).score('affine',pools) for n,v in raw.items()}
                assert levels==arm['lower'] and min(levels.values())>LIMIT
                entry[prefix+'_lower']=min(levels.values())
            else:
                assert status=='unresolved'
        entry['attribution']=('revealed target suffices to force bend' if 'named bend' in statuses
                              else 'unresolved' if 'unresolved' in statuses else 'sharing forces bend')
        entry['lp']=d['lp']
        table.append(entry)
    assert len(table)==66 and sum(x['lp'] for x in table)==saved['lp']
    with (HERE/'regional-disclosure.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(table[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(table)
    source_caps={('Descalvado',key[2],key[-1]):max(rule['proof']['checked'].values())
                 for key,_,_,_,rule in sources()}
    with (HERE/'regional-bolstern.csv').open() as f:
        for row in csv.DictReader(f):
            if row['tile']=='47':
                source_caps['Bolstern',row['sha256'],int(row['read'])]=int(row['upper'])
    lower_edge=max(source_caps.values())
    upper_edge=float('inf')
    for row in table:
        if (row['site'],row['record'],row['read']) not in source_caps:
            continue
        if row['read']==59:
            assert row['maximum']=='global affine' and row['top_two']=='named bend'
            lower_edge=max(lower_edge,row['maximum_upper'])
            upper_edge=min(upper_edge,row['top_two_lower'])
        else:
            assert row['maximum']==row['top_two']=='named bend'
            upper_edge=min(upper_edge,row['maximum_lower'],row['top_two_lower'])
    assert len(source_caps)==4 and lower_edge<=645400000<=LIMIT<=688900000<upper_edge
    print('Simultaneous guaranteed threshold interval in 1e-12 nominal units:',lower_edge,upper_edge,'(right open)')
    print('Verified',len(table),'named-region disclosure pairs; CPU',round(process_time()-start,2))


if __name__=='__main__':
    main()
