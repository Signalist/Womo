"""Read-only Womo reaggregation. Assert expected version before accessing tracked files."""
import csv
import hashlib
import json
import subprocess
from pathlib import Path
import numpy as np
from collections import defaultdict

root=Path('../womo').resolve()
rev=subprocess.check_output(['git','-C',root,'rev-parse','HEAD'],text=True).strip()
assert rev=='cb6939892f8328d34bfe6383e74c6d098300357d'
base=root/'research_v4/task_02_information_for_control'
def aggregate(file):
    raw=defaultdict(list)
    for row in csv.DictReader(file.open()):
        if row['group']=='B':
            raw[row['method']].append((int(row['seed']),float(row['J']),float(row['p0']),int(row['true_j'])))
    return {k:sorted(v) for k,v in raw.items()}
test,outside=(aggregate(base/f) for f in ('test.csv','outside.csv'))
out=dict(revision=rev,source_sha256={},test_B={},outside_B={})
for f in ('test.csv','outside.csv','protocol.json','policy.py'):
    out['source_sha256'][f]=hashlib.sha256((base/f).read_bytes()).hexdigest()
for key,rows in test.items():out['test_B'][key]=dict(J=float(np.mean([v[1] for v in rows])),n=len(rows))
for key,rows in outside.items():
    # p0 denotes probability of the standard mechanism. Check actual group semantics in experiment.py.
    out['outside_B'][key]=dict(p0_min=min(v[2] for v in rows),p0_max=max(v[2] for v in rows),n=len(rows))
Path('results/womo_recomputed.json').write_text(json.dumps(out,indent=2))
