"""Extract adjacent recorded discharge/rest/discharge triples. Only the scorer receives y."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import zipfile
import numpy as np
import pandas as pd
from scipy.io import loadmat

GROUPS={'dev':(2,3),'room':(5,7),'hot':(4,6),'signed':(1,)}
OUT=Path('data/nasa_rw')
def extract_cell(mat,group,cell):
    steps=loadmat(io.BytesIO(mat),squeeze_me=True,struct_as_record=False)['data'].step
    comments=[str(q.comment).strip().lower() for q in steps]
    rows=[]
    counts={'eligible_triples':0,'too_short_or_bad_clock':0,'long_gap':0,'nonfinite':0}
    throughput=0.
    for i,q in enumerate(steps[:-2]):
        time,current=np.atleast_1d(q.time),np.atleast_1d(q.current)
        if len(time)>1:throughput+=np.trapz(abs(current),time)/3600
        eligible={'discharge (random walk)', 'charge (random walk)'} if group==1 else {'discharge (random walk)'}
        if comments[i] not in eligible or comments[i+1]!='rest (random walk)' or comments[i+2] not in eligible:continue
        counts['eligible_triples']+=1
        rest,new=steps[i+1:i+3]
        rt,nt=np.atleast_1d(rest.time),np.atleast_1d(new.time)
        if len(time)<2 or len(rt)<2 or len(nt)<2 or not(time[-1]<=rt[0]<rt[-1]<=nt[0]<nt[1]):
            counts['too_short_or_bad_clock']+=1;continue
        if nt[0]-time[-1]>5 or not (.85<=nt[1]-nt[0]<=1.15):
            counts['long_gap']+=1;continue
        prev_v=np.atleast_1d(q.voltage)
        rv=np.atleast_1d(rest.voltage)
        nv=np.atleast_1d(new.voltage)
        # Deliberate replay budget: final rest voltage is always measured. The other
        # reading is either last loaded voltage or first rest voltage. No loaded
        # voltage on the new step is read. Inputs stop at its first current sample.
        row=dict(group=group,cell=cell,step=i,time_origin=nt[0],time_y=nt[1],
                 old_i=float(current[-1]),new_i=float(np.atleast_1d(new.current)[0]),
                 last_loaded_v=prev_v[-1],first_rest_v=rv[0],anchor_v=rv[-1],
                 rest_start_gap=rt[0]-time[-1],rest_span=rt[-1]-rt[0],to_origin=nt[0]-rt[-1],
                 ah_past=throughput,temperature=float(np.atleast_1d(rest.temperature)[-1]),
                 y1=nv[1])
        if not np.isfinite([v for k,v in row.items() if k!='cell']).all():
            counts['nonfinite']+=1;continue
        rows.append(row)
    return rows,counts

def main():
    parser=argparse.ArgumentParser();parser.add_argument('split',choices=GROUPS)
    split=parser.parse_args().split
    rows=[];manifest=[]
    with zipfile.ZipFile(OUT/'NASA-RW.zip') as outer:
        for g in GROUPS[split]:
            groupfile=next(n for n in outer.namelist() if Path(n).name.startswith(f'{g}. '))
            with zipfile.ZipFile(io.BytesIO(outer.read(groupfile))) as archive:
                for member in archive.namelist():
                    if not(member.endswith('.mat') and 'Matlab/RW' in member and '__MACOSX' not in member):continue
                    cell=Path(member).stem
                    mat=archive.read(member)
                    events,counts=extract_cell(mat,g,cell)
                    manifest.append(dict(group=g,cell=cell,source=member,sha256=hashlib.sha256(mat).hexdigest(),kept=len(events),**counts))
                    rows.extend(events)
    df=pd.DataFrame(rows)
    assert df.cell.nunique()==(4 if split=='signed' else 8) and (df.time_y>df.time_origin).all()
    df.to_csv(OUT/f'events_{split}.csv.gz',index=False,compression=dict(method='gzip',mtime=0))
    Path(f'results/extension/battery_{split}_manifest.json').write_text(json.dumps(manifest,indent=2))
    print(df.groupby('cell').size())
if __name__=='__main__':main()
