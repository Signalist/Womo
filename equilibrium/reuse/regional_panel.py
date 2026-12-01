"""Reprice the archived shared-objective challengers with all but one region free."""
import csv
import sys
from time import process_time

from fixed_geometry import nominal_field
from pressure_gap import read
from read_one import LIMIT, MENU, state
from read_one_precision import native
from regional_price import challengers
from regional_rocks import mandatory
from regional_verify import lower
from reply_unrounded import Independent, N, Plenum, cases as material_cases


def main():
    start=process_time()
    indexed={tuple(d[k] for k in ('panel','source','index','idx')) for d in read('reveal-panel.json.gz')}
    indexed.add(('reservoir','Upper Ness','39',44))
    assert len(indexed)==28
    table=csv.writer(sys.stdout,lineterminator='\n')
    table.writerow(['panel','source','record','read','group','cuts','fixed_digital','fixed_head','fixed_flow',
                    'affine_digital','affine_head','affine_flow'])
    seen=set()
    solves=0
    engines={'head':Independent(N),'flow':Plenum()}
    for panel,source,i,mat,row,*_ in material_cases():
        selected=sorted(key for key in indexed if key[:3]==(panel,source,i))
        if not selected:
            continue
        raw={'digital':None}
        for name,engine in engines.items():
            _,f=nominal_field(engine,mat)
            assert all(state(f)[k]==row[k] for k in ('mass','background'))
            raw[name]=native(f,None)
            solves+=1
        for key in selected:
            cuts=challengers(key)
            loc=MENU[key[-1]]
            result=mandatory(row,loc,cuts,raw)
            for g,v in result.items():
                for mode in ('fixed','affine'):
                    if max(v[mode].values())>LIMIT:
                        assert {name:lower(row,loc,cuts,x,g,mode) for name,x in raw.items()}==v[mode]
                table.writerow([*key,g,len(cuts),*v['fixed'].values(),*v['affine'].values()])
            if not result:
                table.writerow([*key,'',0,*([0]*6)])
            seen.add(key)
    assert seen==indexed
    print('cases',len(seen),'nominal solves',solves,'CPU',round(process_time()-start,2),file=sys.stderr)


if __name__=='__main__':
    main()
