from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse
import json
from world import SYSTEMS
from evaluate import run

def work(spec):
    sys,s,m,seed,cfg=spec
    d=run(sys,s,m,seed,cfg)
    path=Path('runs')/s
    path.mkdir(exist_ok=True)
    d.to_csv(path/f'{sys}_{m}_{seed}.csv',index=False)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('split')
    args=p.parse_args()
    cfg=json.load(open('configs/selected.json'))
    specs=[(sys,args.split,m,seed,cfg[sys].get(m,{})) for sys in SYSTEMS
           for m in ('joint','frozen','partial','info','profile','interp','pod','coda','coda_frozen','gru','context')
           for seed in ((11,17,23,37,41) if m in ('gru','context') and args.split!='pilot' else ((11,) if m in ('gru','context') else (0,)))]
    if args.split=="pilot":
        specs=[entry for entry in specs if entry[2] not in ("coda","coda_frozen")]
    with ProcessPoolExecutor(4) as pool:list(pool.map(work,specs))
