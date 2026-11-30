"""Pin one method-relevant script from each public direct predecessor when available."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path

import requests

queries=[
    ('francoismaze/topodiff',('guid','sample')),
    ('dc-luo/mr_dino',('train','risk')),
    ('Mou-group-UMN/Derivative-informed-training-on-the-fly',('train','loss')),
    ('zecheng-ai/Opt_RNO',('train','optim')),
    ('deng-cy/deep_learning_topology_opt',('solo','main')),
    ('li-zhengz/DiffusionMetamaterials',('sample','generation')),
    ('Tryphon-hub/topopt-benchmark',('topology_utils','benchmark')),
    ('ahnobari/OptimizeAnyTopology2',('sample',)),
]
def audit(item):
    repo,patterns=item
    base='https://api.github.com/repos/'+repo
    out=dict(repo=repo)
    try:
        def get(url):
            r=requests.get(url,timeout=12)
            r.raise_for_status()
            return r
        meta=get(base).json()
        out['code_license_api']=(meta.get('license') or {}).get('spdx_id')
        tree=get(base+'/git/trees/'+meta['default_branch']+'?recursive=1').json()
        out['tree_sha']=tree['sha']
        files=[e for e in tree['tree'] if e.get('size',999999)<150000 and e['path'].endswith(('.py','.m'))]
        chosen=next((e for p in patterns for e in files if p in e['path'].lower()),files[0] if files else None)
        if chosen:
            p=chosen['path']
            url=f'https://raw.githubusercontent.com/{repo}/{tree["sha"]}/{p}'
            data=get(url).content
            Path('sources/'+repo.split('/')[1]+'_example'+Path(p).suffix).write_bytes(data)
            out.update(file=p,url=url,file_sha256=hashlib.sha256(data).hexdigest(),bytes=len(data))
    except Exception as ex:
        out['error']=str(ex)[:180]
    return out
if __name__=='__main__':
    with ThreadPoolExecutor(3) as pool:
        rows=list(pool.map(audit,queries))
    Path('data/manifests/author_code.json').write_text(json.dumps(rows,indent=2))
    for r in rows: print(r['repo'],r.get('file',r.get('error')),r.get('code_license_api'))
