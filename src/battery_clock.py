"""Fixed-timer acquisition stress test and direct replay of the source MATLAB time axis."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import io
import json
import zipfile
import numpy as np
import pandas as pd
from scipy.io import loadmat
from battery_events import GROUPS,OUT
from battery_eval import score,DEST

def read_group(group):
    split=next(k for k,v in GROUPS.items() if group in v)
    chosen=pd.read_csv(OUT/f'events_{split}.csv.gz')
    duration=300. if group in (1,2,3) else 60.
    selected=chosen[chosen.group==group]
    checked=0;rows=[];phase=[]
    with zipfile.ZipFile(OUT/'NASA-RW.zip') as outer:
        path=next(n for n in outer.namelist() if f'/{group}. ' in n)
        with zipfile.ZipFile(io.BytesIO(outer.read(path))) as z:
            for cell,events in selected.groupby('cell'):
                name=next(n for n in z.namelist() if n.endswith('/'+cell+'.mat') and '__MACOSX' not in n)
                steps=loadmat(io.BytesIO(z.read(name)),squeeze_me=True,struct_as_record=False)['data'].step
                current_samples=[]
                for e in events.itertuples(index=False):
                    prev,rest,new=steps[e.step:e.step+3]
                    assert np.isclose(new.time[1],e.time_y,rtol=0,atol=1e-7)
                    assert np.isclose(new.time[0],e.time_origin,rtol=0,atol=1e-7)
                    assert np.allclose([prev.voltage[-1],rest.voltage[0],rest.voltage[-1],new.voltage[1],new.current[0]],
                                       [e.last_loaded_v,e.first_rest_v,e.anchor_v,e.y1,e.new_i],rtol=0,atol=1e-8)
                    assert abs(prev.current[-1]-e.old_i)<1e-8
                    assert abs(rest.temperature[-1]-e.temperature)<1e-8
                    current_samples.append((rest.current[0],rest.current[-1],e.old_i,e.new_i))
                    checked+=1
                    # First observed clock tick at/past a fixed elapsed time. This index is
                    # available online, regardless of whether or when a future switch occurs.
                    index=np.searchsorted(prev.relativeTime,duration-1.1)
                    if index>=len(prev.time):continue
                    # Only keep a completed timed pulse and samples at approximately 1 Hz.
                    # These facts are known before the next load's first current is measured.
                    if abs(prev.relativeTime[-1]-duration)>.1 or prev.relativeTime[index]>duration-.6:continue
                    r=e._asdict()
                    r.update(last_loaded_v=prev.voltage[index],first_rest_v=rest.voltage[1],
                             anchor_v=rest.voltage[0],rest_start_gap=rest.time[0]-prev.time[index],
                             rest_span=rest.time[1]-rest.time[0],to_origin=new.time[0]-rest.time[0],
                             old_i=np.round(prev.current[index]*2)/2,new_i=np.round(new.current[0]*2)/2,
                             temperature=rest.temperature[0])
                    if abs(r['old_i'])>=.25:rows.append(r)
                currents=np.abs(np.array(current_samples))
                phase.append(dict(split=split,cell=cell,n=len(currents),
                             rest_first_p99_A=np.quantile(currents[:,0],.99),
                             rest_anchor_p99_A=np.quantile(currents[:,1],.99),
                             rest_max_A=currents[:,:2].max(),
                             loaded_min_A=currents[:,2:].min()))
    return split,checked,pd.DataFrame(rows),phase

def main():
    blocks={};checked={};phases=[]
    with ProcessPoolExecutor(3) as e:
        for split,n,df,phase in e.map(read_group,range(1,8)):
            phases.extend(phase)
            blocks.setdefault(split,[]).append(df);checked[split]=checked.get(split,0)+n
    pd.DataFrame(phases).to_csv(DEST/'battery_phase_current.csv',index=False)
    tables={s:pd.concat(v,ignore_index=True) for s,v in blocks.items()}
    rows=[]
    for split in ('room','hot'):
        pred=score(tables['dev'],tables[split],split)
        for (group,cell),r in pred.groupby(['group','cell']):
            for m in ('tree_cross','tree_locked','linear_cross','linear_locked','fixed_locked'):
                rows.append(dict(split=split,group=group,cell=cell,method=m,n=len(r),mse_mV2=((r[m]-r.y1)**2).mean()*1e6))
    pd.DataFrame(rows).to_csv(DEST/'battery_clock_cells.csv',index=False)
    (DEST/'battery_source_replay.json').write_text(json.dumps(dict(exact_source_rows=checked,
                                timed_pulse_rows={s:len(q) for s,q in tables.items()}),indent=2))
if __name__=='__main__':main()
