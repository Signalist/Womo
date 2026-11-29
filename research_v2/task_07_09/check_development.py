"""Check the early nine-policy configuration by reproducing both complete development splits."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
root=Path.cwd()
cost={'query_s','weak_s','fit_s','acquire_s','total_s'}
with tempfile.TemporaryDirectory() as directory:
    tmp=Path(directory)
    for f in ['config.json','experiment.py','policy.py']:
        shutil.copy(root/'development_sources'/f,tmp/f)
    shutil.copy(root/'environment.py',tmp/'environment.py')
    env=dict(os.environ,PYTHONPATH=str(root.parent)+os.pathsep+os.environ.get('PYTHONPATH',''))
    for family in ['burgers','allen_cahn']:
        subprocess.run([sys.executable,'experiment.py','dev','--family',family,'--count','4'],cwd=tmp,env=env,check=True)
        for name in ['metrics.jsonl','trace.jsonl']:
            rel=Path('outputs')/f'dev_{family}_0'/name
            a=(root/rel).read_text().splitlines();b=(tmp/rel).read_text().splitlines()
            assert len(a)==len(b)
            for x,y in zip(a,b):
                x=json.loads(x);y=json.loads(y)
                assert {k:v for k,v in x.items() if k not in cost}=={k:v for k,v in y.items() if k not in cost}
            print(family,name,len(a),'identical non-timing fields')
