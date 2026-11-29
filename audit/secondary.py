"""Resolve author download links and sizes for secondary datasets without fetching archives."""
import concurrent.futures
import datetime
import json
import re
from pathlib import Path
from urllib.parse import urljoin

import requests
from bs4 import BeautifulSoup

pages={'TopoDiff':'https://decode.mit.edu/projects/topodiff/','Physion++':'https://dingmyu.github.io/physion_v2/','Physion':'https://physion-benchmark.github.io/','CLEVRER':'https://clevrer.csail.mit.edu/','CALVIN':'https://raw.githubusercontent.com/mees/calvin/main/dataset/README.md','TD-MPC2':'https://www.tdmpc2.com/dataset','Argoverse2':'https://argoverse.github.io/user-guide/datasets/motion_forecasting.html','Waymo':'https://waymo.com/open/data/motion/','DiffPhyCon':'https://raw.githubusercontent.com/AI4Science-WestlakeU/diffphycon/main/README.md','CoDA':'https://raw.githubusercontent.com/yuan-yin/CoDA/main/README.md','PNO':'https://raw.githubusercontent.com/cbuelt/pfno/main/README.MD','OpenTO':'https://huggingface.co/OpenTO/TopoDiT/raw/main/README.md','DiffuMeta':'https://www.research-collection.ethz.ch/entities/publication/','Poseidon':'https://huggingface.co/api/collections/camlab-ethz/poseidon-664fa125729c53d8607e209a','BubbleML2':'https://huggingface.co/datasets/hpcforge/BubbleML_2/raw/main/README.md','LagrangeBench':'https://lagrangebench.readthedocs.io/en/latest/pages/data.html'}
del pages['DiffuMeta']
def read(item):
    k,u=item;out={'url':u}
    try:
        r=requests.get(u,timeout=12);out['http']=r.status_code;r.raise_for_status()
        soup=BeautifulSoup(r.content,'html.parser')
        if k=='Poseidon':
            out['collection']=[(i['type'],i['id']) for i in r.json()['items']]
        urls=[(a.get_text(' ',strip=True),urljoin(u,a['href'])) for a in soup.select('a[href]')]
        urls.extend([('',v.rstrip('.,')) for v in re.findall(r'https?://[^\s)\]"><]+',r.text) if 'raw.' in u or '/raw/' in u])
        relevant=[(l,h) for l,h in urls if re.search(r'licen|dataset|download|\.zip|\.tar|huggingface|training data|dataverse|drive.google|zenodo|figshare|terms of use|agreement',l+' '+h,re.I)]
        out['links']=list(dict.fromkeys(relevant))[:40]
        out['notes']=[s.strip()[:400] for s in soup.get_text('\n').splitlines() if re.search(r'[0-9][0-9.,]*\s*(GB|TB|Hz|FPS|millions?|seconds?)\b|time.?step|licen[cs]e',s,re.I)][:20]
        if k in ['Physion++','CLEVRER','CALVIN','TopoDiff']:
            files=list(dict.fromkeys(h.replace('http://data.csail','https://data.csail') for _,h in relevant if re.search(r'\.zip$|\.tgz$|\.tar.gz$',h)))[:5]
            out['lengths']=[]
            for h in files:
                try:
                    with requests.get(h,headers={'Range':'bytes=0-0'},stream=True,timeout=(4,8)) as resp:out['lengths'].append([h,resp.status_code,resp.headers.get('Content-Range') or resp.headers.get('Content-Length')])
                except Exception as e:out['lengths'].append([h,str(e)[:100]])
    except Exception as e:out['error']=str(e)[:180]
    return k,out
with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:out=dict(pool.map(read,pages.items()))
Path(__file__).with_name('secondary.json').write_text(json.dumps(out,indent=2,ensure_ascii=False)+'\n')
for k,v in out.items():print(k,v.get('http'),v.get('error'),v.get('lengths',''),str(v.get('notes'))[:220])
