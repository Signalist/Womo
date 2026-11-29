"""Fresh local interpreter deployment probe, including imports and first dispatch with installed JIT disk cache."""
import json,subprocess,sys,time
from pathlib import Path
def inner(m):
    import numpy as np
    from common import p1,p2,root,initial,n,rollout,bank,classical,stream
    u=initial(stream(817998,1).random(6),n);a=bank(817998,0,24,3);t=np.broadcast_to(u,(3,n))
    if m=='mpc':op=lambda:classical(u,t,'burgers',1,1.)
    elif m=='value':
        sys.path.insert(0,str(p2));from value import values
        w=np.load(p2/'weights.npz')['burgers_1_927_value'];op=lambda:values(u,a,t,1,1,w,927)
    else:
        w=np.load(p1/'weights.npz')['927'] if m=='direct' else None
        op=lambda:rollout(u,a,'burgers',1,m,927,w)
    costs=[]
    for _ in range(7):
        st=time.perf_counter();op();costs.append(time.perf_counter()-st)
    print(json.dumps(dict(first_dispatch_s=costs[0],resident_s=float(np.median(costs[1:])))))
if __name__=='__main__':
    if len(sys.argv)>1:inner(sys.argv[1])
    else:
        result={}
        for m in ('linear','direct','numeric','mpc','value'):
            t=time.perf_counter();p=subprocess.run([sys.executable,__file__,m],capture_output=True,text=True,check=True)
            result[m]=dict(import_process_seven_calls_s=time.perf_counter()-t,**json.loads(p.stdout))
        Path('cold.json').write_text(json.dumps(result,indent=2)+'\n');print(result)
