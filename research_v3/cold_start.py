"""Measure process creation through first usable result separately from warmed kernel calls."""
import subprocess,sys,time,json
from pathlib import Path
def worker(m):
    import numpy as np
    from common import p1,p2,initial,n,rollout,bank,classical,stream
    u=initial(stream(817998,1).random(6),n);a=bank(817998,0,24,3);target=np.broadcast_to(u,(3,n))
    if m=='mpc':fn=lambda:classical(u,target,'burgers',1,1.)
    elif m=='value':
        sys.path.insert(0,str(p2));from value import values
        w=np.load(p2/'weights.npz')['burgers_1_927_value'];fn=lambda:values(u,a,target,1,1,w,927)
    else:
        w=np.load(p1/'weights.npz')['927'] if m=='direct' else None
        fn=lambda:rollout(u,a,'burgers',1,m,927,w)
    fn();print('ready',flush=True);ts=[]
    for _ in range(10):
        tic=time.perf_counter();fn();ts.append(time.perf_counter()-tic)
    print(np.median(ts),flush=True)
if __name__=='__main__':
    if len(sys.argv)>1:worker(sys.argv[1])
    else:
        out={}
        for m in ('linear','direct','numeric','mpc','value'):
            times=[]
            for _ in range(3):
                start=time.perf_counter()
                with subprocess.Popen([sys.executable,__file__,m],stdout=subprocess.PIPE,text=True) as p:
                    assert p.stdout.readline().strip()=='ready';cold=time.perf_counter()-start
                    hot=float(p.stdout.readline());assert p.wait()==0;times.append([cold,hot])
            out[m]=times
        Path('deployment_latency.json').write_text(json.dumps(out,indent=2)+'\n');print(out)
