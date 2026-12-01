"""Fetch only mapped 2-D hydraulic-conductivity rasters from the Bayer et al. release."""
import hashlib
import json
from pathlib import Path
import re
from urllib.request import Request, urlopen
import xml.etree.ElementTree as ET
from zipfile import ZipFile

import numpy as np

HERE = Path(__file__).resolve().parent
CACHE = HERE.parents[1] / '.cache/aquifers'
MANIFEST = HERE / 'aquifer-sources.json'
SITES = ('Herten','Descalvado')


class ZipRanges:
    def __init__(self, url):
        self.url = url
        with urlopen(Request(url,method='HEAD'),timeout=30) as stream:
            self.size = int(stream.headers['Content-Length'])
        self.pos = 0
        self.received = 0
        self.fetch(max(0,self.size-131072),self.size)

    def seekable(self):
        return True

    def seek(self,offset,whence=0):
        self.pos = (0,self.pos,self.size)[whence] + offset
        if self.pos < 0:
            raise OSError('negative archive position')
        return self.pos

    def tell(self):
        return self.pos

    def fetch(self,left,right):
        assert 0 <= left < right <= self.size and self.received+right-left <= 10*2**20
        token = f'{left}-{right-1}'
        req = Request(self.url+'?bytes='+token,headers={'Range':'bytes='+token})
        with urlopen(req,timeout=40) as stream:
            assert stream.status == 206 and stream.headers['Content-Range'] == f'bytes {token}/{self.size}'
            data = stream.read(right-left+1)
        assert len(data) == right-left
        self.start, self.data = left, data
        self.received += len(data)

    def read(self,size=-1):
        right = self.size if size < 0 else min(self.size,self.pos+size)
        if right <= self.pos:
            return b''
        if self.pos < self.start or right > self.start+len(self.data):
            self.fetch(self.pos,right)
        data = self.data[self.pos-self.start:right-self.start]
        self.pos = right
        return data


def decode(raw):
    image = ET.fromstring(raw).find('ImageData')
    extent = list(map(int,image.attrib['WholeExtent'].split()))
    dimensions = [b-a+1 for a,b in zip(extent[::2],extent[1::2],strict=True)]
    dx,dy,dz = map(float,image.attrib['Spacing'].split())
    assert dimensions[2]>1 and min(dimensions[:2])==1 and dx==dy==dz
    prop = image.find(".//DataArray[@Name='Hydraulic conductivity [m/s]']")
    assert prop is not None and prop.attrib['format']=='ascii'
    field = np.fromstring(prop.text,sep=' ').reshape(dimensions[::-1]).squeeze()
    assert field.shape==(dimensions[2],max(dimensions[:2]))
    return field[::-1],dx,('x' if dimensions[0]>1 else 'y')


def fetch():
    locked = json.loads(MANIFEST.read_text()) if MANIFEST.exists() else None
    CACHE.mkdir(parents=True,exist_ok=True)
    result = []
    for site in SITES:
        url = f'https://store.pangaea.de/Publications/Bayer_et_al_2015/{site}-analog.zip'
        reader = ZipRanges(url)
        with ZipFile(reader) as archive:
            sections = sorted((v for v in archive.infolist() if re.fullmatch(
                site+r'-analog/data/section(?:[0-9]+|-left|-right)\.vti',v.filename)),key=lambda v:v.filename)
            assert len(sections)==(6 if site=='Herten' else 5)
            for item in sections:
                name = Path(item.filename).name
                reader.fetch(item.header_offset,min(reader.size,item.header_offset+item.compress_size+2048))
                raw = archive.read(item)
                field,pitch,axis = decode(raw)
                row = dict(site=site,file=name,url=url,member=item.filename,bytes=len(raw),
                           sha256=hashlib.sha256(raw).hexdigest(),shape=list(field.shape),
                           pitch_m=pitch,flow_axis=axis)
                if locked is not None:
                    assert row == locked[len(result)]
                local = CACHE/(site+'-'+name)
                temp = local.with_suffix('.part')
                temp.write_bytes(raw)
                temp.replace(local)
                result.append(row)
        print(site,'range bytes',reader.received)
    if locked is None:
        MANIFEST.write_text(json.dumps(result,indent=2)+'\n')
    else:
        assert result==locked


def windows():
    for meta in json.loads(MANIFEST.read_text()):
        path = CACHE/(meta['site']+'-'+meta['file'])
        raw = path.read_bytes()
        assert hashlib.sha256(raw).hexdigest()==meta['sha256']
        f,pitch,axis = decode(raw)
        assert list(f.shape)==meta['shape'] and pitch==meta['pitch_m'] and axis==meta['flow_axis']
        nz,nx = (v//32 for v in f.shape)
        n = nx*nz
        chosen = range(n) if n<=12 else [(2*j+1)*n//24 for j in range(12)]
        for i in chosen:
            z = (f.shape[0]%32)//2 + 32*(i//nx)
            x = (f.shape[1]%32)//2 + 32*(i%nx)
            a = f[z:z+32,x:x+32]
            yield meta['site'], meta['file'], z, x, a


if __name__=='__main__':
    fetch()
