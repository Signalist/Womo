"""Read the requested primary sources. Keep documents and provenance in the project."""
import concurrent.futures
import hashlib
import json
import subprocess
from pathlib import Path

import requests

opento_rev = 'c553a645a10feb46d4906c899fd354c1f8f2db13'
urls = {
    'open_sample.parquet': f'https://huggingface.co/datasets/OpenTO/OpenTO/resolve/{opento_rev}/data/NITO_test-00000-of-00001.parquet',
    'oat.pdf': 'https://proceedings.neurips.cc/paper_files/paper/2025/file/e18bc16dc2a8819e391bdfc467459295-Paper-Conference.pdf',
    'oat_tree.json': 'https://api.github.com/repos/ahnobari/OptimizeAnyTopology/git/trees/main?recursive=1',
    'topodit.json': 'https://huggingface.co/api/models/OpenTO/TopoDiT',
    'opento.json': 'https://huggingface.co/api/datasets/OpenTO/OpenTO',
    'topodiff.html': 'https://decode.mit.edu/projects/topodiff/',
    'diffumeta.json': 'https://api.github.com/repos/li-zhengz/DiffusionMetamaterials',
    'solocode.json': 'https://api.github.com/repos/deng-cy/deep_learning_topology_opt/git/trees/master?recursive=1',
    'cheng.pdf': 'https://raw.githubusercontent.com/mlresearch/v267/main/assets/cheng25f/cheng25f.pdf',
    'worth.pdf': 'https://www.research-collection.ethz.ch/server/api/core/bitstreams/6dcc4b50-68cb-424d-9cb1-bf568fb78258/content',
}
for name, arxiv in {'dino':'2206.10745','mrdino':'2305.20053','solo':'2002.01927','rom':'2004.05756','oat3d':'2611.29253','topoedit':'2602.22430','cindm':'2401.13171','stc':'2609.32797','topodiff_paper':'2208.09591'}.items():
    urls[name+'.pdf'] = 'https://arxiv.org/pdf/'+arxiv

def download(item):
    name, url = item
    path = Path('sources')/name
    try:
        resp = requests.get(url,timeout=20)
        resp.raise_for_status()
        if name.endswith('.pdf') and resp.content[:4]!=b'%PDF':
            raise ValueError('non-PDF response')
        path.write_bytes(resp.content)
        if name.endswith('.pdf'):
            subprocess.run(['pdftotext','-layout',path,path.with_suffix('.txt')],check=True)
        return dict(name=name,url=url,bytes=len(resp.content),sha256=hashlib.sha256(resp.content).hexdigest())
    except Exception as e:
        return dict(name=name,url=url,error=str(e).split('?')[0][:500])

if __name__=='__main__':
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        rows=list(pool.map(download,urls.items()))
    Path('data/manifests/sources.json').write_text(json.dumps(rows,indent=2))
    for r in rows:
        print(r['name'],r.get('bytes',r.get('error')))
