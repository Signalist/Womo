import json
from pathlib import Path
import numpy as np
from scipy.integrate import solve_ivp
from physics import initial,coordinates,evolve,rel
from environment import physical,rng
rows=[]
for fam in ('burgers','allen_cahn'):
    for level in 'ABC':
        c=physical(8200,fam,level);d=np.array([.92,.98,.45,.98,.57,.96]);T=.6
        n=192;x=coordinates(n);k=np.fft.rfftfreq(n,1/n)
        def rhs(_,u):
            z=np.fft.rfft(u);q=np.fft.rfft(u*u)
            rhs=-c[0]*k*k*z+c[1]*1j*k*q/2+c[2]*z+c[3]*np.fft.rfft(u**3)+c[4]*1j*k*z+c[5]*q
            rhs[1:]-=c[6]*z[1:];rhs[n//3:]=0
            return np.fft.irfft(rhs,n)+.45*np.sin(2*x+1.1)
        sol=solve_ivp(rhs,(0,T),initial(d,n),method='DOP853',rtol=1e-10,atol=1e-12,t_eval=[T])
        assert sol.success
        for m in (48,96,192):
            f=.45*np.sin(2*coordinates(m)+1.1);v=initial(d,m)
            z=evolve(v,c,f,.03,20,24)[-1];r=sol.y[::n//m,-1]
            a=evolve(v,c,f,.03,20,12 if m==192 else 6)[-1]
            rows.append(dict(family=fam,level=level,n=m,spectral_diff=rel(z,r),dt_refine=rel(a,z)))
Path('convergence.json').write_text(json.dumps(rows,indent=2)+'\n')
print(rows)
