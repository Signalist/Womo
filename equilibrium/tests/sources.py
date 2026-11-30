from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from hashlib import sha256
import subprocess,json,requests
folder=Path('equilibrium/sources')
urls={
'cas':'https://arxiv.org/pdf/2610.14996',
'compliance':'https://d-nb.info/1167761863/34',
'cre':'https://orbiserver.uni.lu/bitstream/10993/18972/1/Manuscript_s4.pdf',
'adaptive':'https://arxiv.org/pdf/2502.10084',
'stolpe':'https://backend.orbit.dtu.dk/ws/files/190437058/Stolpe2019_Article_Fail_safeTrussTopologyOptimiza.pdf',
'activelearn':'https://web.mit.edu/jaillet/www/general/neurips24a.pdf'}
def get(item):
    name,url=item
    try:
        r=requests.get(url,timeout=30)
        r.raise_for_status()
        assert r.content.startswith(b'%PDF')
        p=folder/(name+'.pdf')
        p.write_bytes(r.content)
        subprocess.run(['pdftotext','-layout',p,p.with_suffix('.txt')],check=True)
        return dict(name=name,url=url,sha256=sha256(r.content).hexdigest(),bytes=len(r.content))
    except Exception as e:
        return dict(name=name,url=url,error=str(e))
with ThreadPoolExecutor(3) as pool:
    rows=list(pool.map(get,urls.items()))
Path('equilibrium/configs/sources.json').write_text(json.dumps(rows,indent=1))
