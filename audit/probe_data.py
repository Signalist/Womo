"""Read bounded public data ranges or small whole files, without loading untrusted pickles."""
import concurrent.futures
import hashlib
import io
import json
import struct
import zipfile
from pathlib import Path

import h5py
import numpy as np
import pyarrow.parquet as pq
import requests
from scipy.io import loadmat

root=Path(__file__).resolve().parents[1]
sources=json.loads((root/'audit/sources_index.json').read_text())
class RangeFile(io.RawIOBase):
    def __init__(self,url,size):
        self.url=url;self.size=size;self.pos=0;self.blocks={};self.received=0
    def seekable(self):return True
    def readable(self):return True
    def tell(self):return self.pos
    def seek(self,i,whence=0):
        self.pos=(0,self.pos,self.size)[whence]+i
        return self.pos
    def readinto(self,b):
        s=self.read(len(b));b[:len(s)]=s;return len(s)
    def read(self,n=-1):
        n=min(self.size-self.pos,n if n>=0 else self.size)
        if n>6_000_000:raise ValueError('single range too large')
        buf=bytearray()
        while len(buf)<n:
            start=self.pos//131072*131072
            end=min(self.size,start+131072)-1
            if start not in self.blocks:
                if self.received>=12_000_000:raise ValueError('sample read budget')
                with requests.get(self.url,params={'womo_block':start},headers={'Range':f'bytes={start}-{end}'},stream=True,timeout=(5,10)) as r:
                    if r.status_code!=206 or r.headers.get('Content-Range')!=f'bytes {start}-{end}/{self.size}':
                        raise ValueError(f'inexact range {r.status_code} {r.headers.get("Content-Range")}')
                    data=r.content
                    if len(data)!=end-start+1:raise ValueError('short read')
                    self.blocks[start]=data;self.received+=len(data)
            offset=self.pos-start
            data=self.blocks[start][offset:offset+n-len(buf)]
            buf.extend(data);self.pos+=len(data)
        return bytes(buf)

def probe(key):
    out={'key':key}
    stream=None
    try:
        if key=='MDBench':
            url='https://zenodo.org/api/records/17611099/files/processed.zip/content'
            stream=RangeFile(url,475908142);out['url']=url
            with zipfile.ZipFile(stream) as archive:
                names=[s for s in archive.infolist() if s.filename.endswith('.npz') and s.file_size<1800000 and s.compress_size<1800000 and '__MACOSX' not in s.filename]
                out['candidate_count']=len(names);out['examples']=[s.filename for s in names[:15]]
                chosen=[]
                for kind in ['ode','pde']:
                    pool=[s for s in names if ('/'+kind+'/') in '/'+s.filename.lower() or ('/'+kind+'_') in '/'+s.filename.lower()]
                    if pool:chosen.append(min(pool,key=lambda s:abs(s.file_size-150000)))
                if not chosen:chosen=names[:2]
                out['members']={}
                for entry in chosen:
                    b=archive.read(entry)
                    with np.load(io.BytesIO(b),allow_pickle=False) as data:
                        out['members'][entry.filename]={'sha256':hashlib.sha256(b).hexdigest(),'fields':{k:dict(shape=data[k].shape,dtype=str(data[k].dtype),first=float(data[k].flat[0])) for k in data if k in ('t','u','du','x','y','z')}}
                if not chosen:raise ValueError('no candidate')
        elif key=='PDE-FIND':
            entry=requests.get('https://api.github.com/repos/snagcliffs/PDE-FIND/contents/Datasets/burgers.mat',timeout=12).json()
            url=entry['download_url'];out['url']=url
            b=requests.get(url,timeout=15);b.raise_for_status();b=b.content
            assert len(b)==entry['size']
            out.update(git_blob=entry['sha'],received=len(b),sha256=hashlib.sha256(b).hexdigest())
            d=loadmat(io.BytesIO(b));out['fields']={k:dict(shape=v.shape,dtype=str(v.dtype),first=float(np.real(v.flat[0]))) for k,v in d.items() if not k.startswith('_')}
            out['coordinate_spacings']={k:float(np.median(np.diff(d[k].ravel()))) for k in ('x','t') if k in d}
        else:
            repo={'PDEBench':'pdebench/Burgers','PDEArena':'pdearena/NavierStokes-2D-conditoned','GrayScott':'polymathic-ai/gray_scott_reaction_diffusion','RayleighBenard':'polymathic-ai/rayleigh_benard','OpenTO':'OpenTO/OpenTO','RealPDE':'AI4Science-WestlakeU/RealPDEBench'}[key]
            page='https://huggingface.co/datasets/'+repo
            meta=sources[page]
            if key=='RealPDE':
                url=page+'/resolve/'+meta['revision']+'/cylinder/channels.json';out['url']=url
                r=requests.get(url,timeout=15);r.raise_for_status();out['channels']=r.json();out['received']=len(r.content);out['status']='schema_read';return out
            if key=='OpenTO':
                name='data/NITO_test-00000-of-00001.parquet'
                url=page+'/resolve/'+meta['revision']+'/'+name;out['url']=url
                r=requests.get(url,timeout=20);r.raise_for_status()
                assert len(r.content)==2702272
                pf=pq.ParquetFile(io.BytesIO(r.content))
                batch=next(pf.iter_batches(batch_size=1))
                out.update(received=len(r.content),rows=pf.metadata.num_rows,schema=str(batch.schema)[:2500],sha256=hashlib.sha256(r.content).hexdigest())
            else:
                name,size=next((f,s) for f,s in meta['files_sample'] if f.endswith(('.hdf5','.h5')))
                url=page+'/resolve/'+meta['revision']+'/'+name
                stream=RangeFile(url,size);out.update(url=url,shard_bytes=size)
                with h5py.File(stream,'r') as f:
                    fields={}
                    def visit(k,v):
                        if isinstance(v,h5py.Dataset):fields[k]=dict(shape=v.shape,dtype=str(v.dtype),units=str(v.attrs.get('units','unknown')))
                    f.visititems(visit);out['fields']=fields
                    samples={}
                    for k,v in fields.items():
                        if not v['shape'] or not all(v['shape']):continue
                        if k.endswith(('/dt','/t')) or any(x in k.lower() for x in ['coord','time','tensor','velocity','field','/u','/v','data']):
                            d=f[k];sl=(0,)*(d.ndim-1)+(slice(0,2),)
                            samples[k]=np.asarray(d[sl]).tolist()
                            if len(samples)>=6:break
                    out['samples']=samples
        out['status']='payload_read'
    except Exception as e:out.update(status='incomplete',error=str(e)[:400])
    if stream:out['received']=stream.received
    return out
if __name__=='__main__':
    keys=['MDBench','PDE-FIND','OpenTO','PDEBench','PDEArena','GrayScott','RayleighBenard','RealPDE']
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        records=list(pool.map(probe,keys))
    (root/'audit/data_probes.json').write_text(json.dumps(records,ensure_ascii=False,indent=2,default=str)+'\n')
    for r in records:print(r['key'],r['status'],r.get('received'),r.get('error',''))
