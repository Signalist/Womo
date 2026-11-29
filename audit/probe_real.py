"""Validate one complete public cylinder shard in temporary space, keep schema and sample statistics."""
import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np
import pyarrow as pa
import requests

base=Path(__file__).resolve().parent
meta=json.loads((base/'sources_index.json').read_text())['https://huggingface.co/datasets/AI4Science-WestlakeU/RealPDEBench']
name='cylinder/hf_dataset/real/data-00072-of-00073.arrow'
url=meta['url']+'/resolve/'+meta['revision']+'/'+name
out={'url':url,'expected_bytes':392398616,'received':0}
try:
    with tempfile.TemporaryFile(dir=base) as tmp, requests.get(url,stream=True,timeout=(6,25)) as r:
        r.raise_for_status()
        digest=hashlib.sha256()
        for chunk in r.iter_content(1<<20):
            out['received']+=len(chunk)
            if out['received']>out['expected_bytes']:raise ValueError('excess bytes')
            digest.update(chunk);tmp.write(chunk)
        assert out['received']==out['expected_bytes']
        tmp.seek(0)
        reader=pa.ipc.open_stream(tmp)
        batch=reader.read_next_batch()
        out.update(status='record_batch_read',sha256=digest.hexdigest(),batch_rows=batch.num_rows,schema=str(reader.schema)[:3500],samples={})
        for idx,v in enumerate(batch.schema):
            col=batch.column(idx)
            while pa.types.is_list(col.type) or pa.types.is_large_list(col.type) or pa.types.is_fixed_size_list(col.type):
                col=col.values
            if pa.types.is_floating(col.type):
                out['samples'][v.name]=col.slice(0,4).to_pylist()
            elif pa.types.is_binary(col.type) or pa.types.is_large_binary(col.type):
                val=col[0].as_buffer()
                out['samples'][v.name]={'bytes':val.size,'prefix_hex':val.slice(0,12).to_pybytes().hex()}
                if v.name in ('u','v','vo'):
                    wave=np.frombuffer(val,dtype='<f4').reshape(3990,64,128)
                    out['samples'][v.name].update(first_four=wave[0,0,:4].tolist(),frame0_rms=float(np.sqrt(np.mean(wave[0]**2))))
                if v.name=='t':
                    ts=np.frombuffer(val,dtype='<f8')
                    out['time_axis']=dict(first=ts[:4].tolist(),median_step=float(np.median(np.diff(ts))),last=float(ts[-1]))
            else:out['samples'][v.name]=str(col.slice(0,1).to_pylist())[:180]
except Exception as e:out.update(status='incomplete',error=str(e)[:260])
(base/'real_shard.json').write_text(json.dumps(out,indent=2)+'\n')
print(out['status'],out['received'],out.get('error',''))
