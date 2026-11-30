"""Raw micro-CT volumes in acquisition order (z, y, x); no synthetic phases."""
import subprocess
from itertools import product
from pathlib import Path
import numpy as np
from PIL import Image
from fetch import CACHE, HERE

NAMES=('fiber','nmc','graphite','berea')
# SI conductivities for heat; normalized open pore = 1 for electrical/ionic transport.
PROPERTIES={'fiber':(.026,12.),'nmc':(1.,0.),'graphite':(1.,0.),'berea':(1.,0.)}
PITCH_UM={'fiber':1.3,'nmc':.398,'graphite':.126,'berea':5.345}


def volume(name):
    if name=='berea':
        raw=CACHE/'Berea.raw'
        if not raw.exists():
            with raw.open('wb') as out:
                subprocess.run(['7z','x','-so',str(CACHE/'Berea.7z'),'Berea.raw'],stdout=out,check=True)
        a=np.memmap(raw,dtype='u1',mode='r',shape=(400,400,400))
    else:
        with Image.open(CACHE/(name+'.tif')) as im:
            a=np.empty((im.n_frames,im.height,im.width),dtype='u1')
            for i in range(len(a)):
                im.seek(i)
                a[i]=np.asarray(im)
        if name=='fiber':
            a=(a>=90).astype('u1')
    return a


def tickets(name,shape,n=20):
    """Disjoint 2x2x2 eight-cube batches; one candidate qualification per ticket."""
    origins=list(product(*(range((s%(2*n))//2,s-2*n+1,2*n) for s in shape)))
    rng=np.random.default_rng(72801+NAMES.index(name))
    return [origins[i] for i in rng.permutation(len(origins))]


def masks(a,origin,n):
    return np.array([a[z:z+n,y:y+n,x:x+n] for dz,dy,dx in product((0,n),repeat=3)
                     for z,y,x in [(origin[0]+dz,origin[1]+dy,origin[2]+dx)]])
