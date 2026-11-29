"""Index public author repositories and dataset records. Never follow weight links."""
import concurrent.futures
import datetime
import hashlib
import json
import re
import sys
from pathlib import Path
from urllib.parse import urlparse

import requests
from bs4 import BeautifulSoup

root = Path(__file__).resolve().parents[1]
sections = re.split(r'^# Task (\d+)\. ', Path(sys.argv[1]).read_text(), flags=re.M)[1:]
extra = {
 1: ['https://arxiv.org/abs/2609.34715','https://arxiv.org/abs/2607.21644','https://arxiv.org/abs/2607.25337'],
 2: ['https://arxiv.org/abs/2502.12902','https://arxiv.org/abs/2610.38273','https://arxiv.org/abs/2512.12749'],
 3: ['https://github.com/PolymathicAI/walrus','https://huggingface.co/polymathic-ai/walrus','https://github.com/functoreality/pdeformer-2'],
 4: ['https://arxiv.org/abs/2403.12553','https://github.com/neuraloperator/CoDA-NO'],
 5: ['https://arxiv.org/abs/2607.21644'],
 6: ['https://arxiv.org/abs/2606.27354','https://github.com/tum-pbs/apebench'],
 7: ['https://arxiv.org/abs/2509.20529','https://arxiv.org/abs/2007.02848','https://arxiv.org/abs/2606.12182'],
 8: ['https://arxiv.org/abs/2609.12493'],
 9: ['https://arxiv.org/abs/2408.01536','https://arxiv.org/abs/2606.12182'],
 10:['https://arxiv.org/abs/2512.24497','https://github.com/facebookresearch/jepa-wms','https://arxiv.org/abs/2607.21644'],
 11:['https://huggingface.co/OpenTO/TopoDiT','https://github.com/ahnobari/OptimizeAnyTopology2'],
 12:['https://doi.org/10.1007/s44379-026-00085-9','https://github.com/yuan-yin/CoDA'],
 13:['https://arxiv.org/abs/2608.28515','https://arxiv.org/abs/2606.27354']}
extra[1] += ['https://huggingface.co/datasets/polymathic-ai/gray_scott_reaction_diffusion','https://darus.uni-stuttgart.de/api/datasets/:persistentId/?persistentId=doi:10.18419/darus-2986']
extra[4] += ['https://huggingface.co/datasets/polymathic-ai/rayleigh_benard']
extra[10] += ['https://github.com/mees/calvin']
extra[1] += ['https://huggingface.co/datasets/pdebench/Burgers','https://huggingface.co/datasets/pdearena/NavierStokes-2D-conditoned']
extra[4] += ['https://hpcforge.github.io/BubbleML/','https://lagrangebench.readthedocs.io/en/latest/pages/data.html','https://papers.neurips.cc/paper_files/paper/2025/hash/18d2e6c115da385ff6a7ac53655ae95e-Abstract-Datasets_and_Benchmarks_Track.html']
extra[5] += ['https://arxiv.org/abs/2407.06494']
extra[11] += ['https://zenodo.org/records/18598194','https://github.com/francoismaze/topodiff']
extra[13] += ['https://arxiv.org/abs/2611.29609','https://argoverse.github.io/user-guide/datasets/motion_forecasting.html','https://waymo.com/open/data/motion/']
extra[2] += ['https://arxiv.org/abs/2407.06494']
extra[3] += ['https://arxiv.org/abs/2405.19101','https://huggingface.co/hzk17/DPOT']
extra[4] += ['https://huggingface.co/datasets/hpcforge/BubbleML_2','https://zenodo.org/records/10021925']
extra[7] += ['https://clevrer.csail.mit.edu/']
extra[8] += ['https://github.com/mees/calvin']
extra[10] += ['https://www.tdmpc2.com/dataset']
extra[11] += ['https://www.research-collection.ethz.ch/handle/20.500.11850/746797']
extra[12] += ['https://arxiv.org/abs/2202.01889']
extra[3] += ['https://huggingface.co/datasets/camlab-ethz/CE-RP','https://huggingface.co/camlab-ethz/Poseidon-T']
extra[5] += ['https://arxiv.org/abs/2611.33745']
extra[10] += ['https://huggingface.co/datasets/nicklashansen/tdmpc2']
extra[11] += ['https://www.research-collection.ethz.ch/items/a6cadc6b-a3a6-48f9-b223-88d414524923']
extra[13] += ['https://arxiv.org/abs/2501.16411','https://arxiv.org/abs/2410.05363']
tasks = {int(n):sorted(set(re.findall(r'\]\((https?://[^)\s]+)\)', body)+extra[int(n)])) for n,body in zip(sections[::2], sections[1::2])}
def get(url):
    r = requests.get(url, timeout=(5,16), stream=True)
    data=bytearray()
    for block in r.iter_content(16384):
        data.extend(block)
        if len(data)>2500000:break
    r.close()
    return r,bytes(data)
def index(url):
    out={'url':url,'checked_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'downloads':[]}
    def fetch(u):
        r,b=get(u)
        out['downloads'].append({'url':u,'status':r.status_code,'bytes_read':len(b),'sha256':hashlib.sha256(b).hexdigest()})
        r.raise_for_status()
        return b
    try:
        host=urlparse(url).netloc
        if host=='github.com':
            repo='/'.join(urlparse(url).path.strip('/').split('/')[:2])
            try:
                info=json.loads(fetch('https://api.github.com/repos/'+repo))
                out.update(branch=info['default_branch'],code_license=(info.get('license') or {}).get('spdx_id'),updated=info['pushed_at'])
            except requests.RequestException:pass
            target='https://raw.githubusercontent.com/'+repo+'/'+out.get('branch','HEAD')+'/README.md'
            try:
                content=fetch(target).decode(errors='replace')
            except requests.RequestException:
                readme=json.loads(fetch('https://api.github.com/repos/'+repo+'/readme'))
                import base64
                content=base64.b64decode(readme['content']).decode(errors='replace')
            out['data_links']=list(dict.fromkeys(u.rstrip('.') for u in re.findall(r'https?://[^<)\s"\]]+',content) if re.search('zenodo|huggingface|darus|figshare|data|drive.google|globus|kaggle|dropbox',u,re.I)))[:35]
            out['field_notes']=[line.strip()[:350] for line in content.splitlines() if re.search(r'license|[0-9] ?(GB|TB|MB)|time step|timestep|spatial resolution|time resolution|\.h5|\.npz|\.hdf5',line,re.I)][:30]
        elif host=='huggingface.co':
            repo=urlparse(url).path.strip('/')
            isdata=repo.startswith('datasets/')
            api='https://huggingface.co/api/'+(repo if isdata else 'models/'+repo)
            d=json.loads(fetch(api+'?blobs=true'))
            files=d.get('siblings') or []
            out.update(revision=d['sha'],license=(d.get('cardData') or {}).get('license'),gated=d.get('gated'),file_count=len(files),listed_bytes=sum(f.get('size',0) or 0 for f in files),used_storage=d.get('usedStorage'),files_sample=[(f['rfilename'],f.get('size')) for f in files[:25]])
            card=fetch('https://huggingface.co/'+repo+'/raw/'+d['sha']+'/README.md').decode(errors='replace')
            out['field_notes']=[l.strip()[:350] for l in card.splitlines() if re.search('GB|TB|time|resolution|unit|field|velocity|duration|fps|shape|channel|license|sensor',l,re.I)][:45]
        elif host=='zenodo.org':
            d=json.loads(fetch(url.replace('/records/','/api/records/')))
            out.update(revision=d['metadata'].get('version'),license=d['metadata'].get('license'),files=[(f['key'],f['size'],f['checksum']) for f in d['files']],access=d['metadata'].get('access_right'))
        elif '/api/datasets/' in url:
            v=json.loads(fetch(url))['data']['latestVersion']
            out.update(revision=[v['versionNumber'],v['versionMinorNumber']],license=v.get('license'),terms=v.get('termsOfUse'),files=[(f.get('directoryLabel','')+'/'+f['label'],f['dataFile']['filesize'],f['dataFile']['id']) for f in v['files']])
        else:
            page=BeautifulSoup(fetch(url),'html.parser')
            out['title']=page.title.get_text(strip=True) if page.title else ''
            out['metadata_description']=(page.select_one('meta[name=description]') or {}).get('content','')[:600]
        out['status']='metadata_read'
    except Exception as e:
        out.update(status='incomplete',error=str(e)[:240])
    return out
urls=sorted(set().union(*tasks.values()))
cache=root/'audit'/'sources_index.json'
records=json.loads(cache.read_text()) if cache.exists() else {}
needed=[u for u in urls if records.get(u,{}).get('status')!='metadata_read']
with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
    records.update(zip(needed,pool.map(index,needed)))
records={u:records[u] for u in urls}
for n,urls in tasks.items():
    (root/f'task_{n:02d}'/'sources.json').write_text(json.dumps([records[u] for u in urls],ensure_ascii=False,indent=2)+'\n')
(root/'audit'/'sources_index.json').write_text(json.dumps(records,ensure_ascii=False,indent=2)+'\n')
print(len(records),'URLs',sum(x['status']=='metadata_read' for x in records.values()),'metadata read')
