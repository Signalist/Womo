import csv,gzip,json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from experiment import cfg,work
for stage in ('test','edge'):
    with open(stage+'_cost.csv') as f:worlds=list(csv.DictReader(f))
    with gzip.open(stage+'_trace.jsonl.gz','rt') as trace,ProcessPoolExecutor(5) as ex:
        keys=[(int(r['seed']),r['family'],stage,r['variant']) for r in worlds];checked=0;unique=0
        for _,tr,cost in ex.map(work,keys):
            unique+=cost['actual_queries']
            for row in tr:
                ref=json.loads(next(trace))
                assert {k:v for k,v in row.items() if k!='select_s'}=={k:v for k,v in ref.items() if k!='select_s'}
                checked+=1
        assert not trace.readline()
        print(stage,'exact reproduction of non-timing fields:',checked,'updates,',unique,'distinct acquisitions.')
