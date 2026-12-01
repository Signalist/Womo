"""Check whether the public Perugia valve test contains the paper's observables."""
import csv
from hashlib import md5, sha256
from pathlib import Path
from urllib.request import urlopen

import numpy as np
from scipy.io import loadmat

HERE = Path(__file__).resolve().parent
URL = 'https://zenodo.org/api/records/5535442/files/5u_q015.mat/content'
DIGEST = '548b09dfda89bb355e987647f5885790'
LOCK = 'f82cfe0ada1b43438b6c08c29f88d965efba582b1bd50c048a1011ecc15b4361'


def main():
    path = HERE.parents[1]/'.cache/perugia/5u_q015.mat'
    if path.exists():
        payload = path.read_bytes()
    else:
        with urlopen(URL,timeout=20) as request:
            payload = request.read(2_000_000)
    assert md5(payload).hexdigest()==DIGEST and sha256(payload).hexdigest()==LOCK
    if not path.exists():
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_bytes(payload)
    data = loadmat(path,squeeze_me=True)
    t = data.pop('t')
    channels = sorted(name for name in data if not name.startswith('__'))
    assert t.size==22529 and np.array_equal(t,np.arange(-2048,20481)/2048)
    assert channels==['h1','h32','h4','h5','h54','h56','h58','h5u','h6','h7','h8']
    table = []
    for name in channels:
        head = data[name]
        assert t.shape==head.shape and np.isfinite(head).all()
        table.append(dict(channel=name,n=len(head),start_s=t[0],end_s=t[-1],samples_per_second=2048,
                          premedian_m=np.median(head[t<0]),postmedian_m=np.median(head[t>=9]),
                          minimum_m=head.min(),maximum_m=head.max(),maximum_at_s=t[head.argmax()]))
    with (HERE/'perugia-valve-schema.csv').open('w') as f:
        writer = csv.DictWriter(f,fieldnames=list(table[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(table)
    print(len(channels),'head channels; file has no flow or repeated interventions:',LOCK)


if __name__=='__main__':
    main()
