"""Policy-side weak observations, fits and expected information; no oracle imports."""
import numpy as np

def weak(obs,sigma):
    n=obs.shape[-1];modes=np.arange(6)
    ff=lambda a:np.fft.rfft(a,axis=-1)[...,:6]/n
    s=ff(obs);q=ff(obs**2-sigma**2);cube=ff(obs**3-3*sigma**2*obs)
    feats=np.stack([-modes*modes*s,1j*modes*q/2,s,cube,1j*modes*s,q],axis=-1)
    # Two compact test functions. Store within-trajectory statistics as one group.
    t=np.arange(9)*.03
    weights=.03/3*np.array([1,4,2,4,2,4,2,4,1])
    weights_h=weights*np.sin(np.pi*t/t[-1])**2
    weights_hp=weights*np.pi/t[-1]*np.sin(2*np.pi*t/t[-1])
    G=np.zeros((7,7))
    for j in (0,4):
        A=np.einsum('t,tkp->kp',weights_h,feats[j:j+9])
        y=-weights_hp@s[j:j+9]
        xy=np.column_stack((A,y))/weights_h.sum()
        G+=(xy.conj().T@xy).real
    noise_energy=2*len(modes)*sigma**2/n*np.sum(weights_hp**2)/weights_h.sum()**2
    return G,noise_energy

def fit(g,allowed,core,small):
    active=np.asarray(allowed,int)
    out=np.zeros(6)
    for _ in range(7):
        A=g[np.ix_(active,active)]
        ridge=1e-8*(np.diag(A)+1e-8)
        coef=np.linalg.solve(A+np.diag(ridge),g[active,-1])
        out[:]=0;out[active]=coef
        out[0]=np.clip(out[0],.005,.18)
        out[1:]=np.clip(out[1:],-2,2)
        size=abs(out[active])*np.sqrt(np.maximum(np.diag(A),0)/max(g[-1,-1],1e-12))
        keep=np.isin(active,core)|(size>=small)
        if keep.all():break
        active=active[keep]
    return out

def errors(gs,c):
    r=np.r_[c,-1.]
    return np.maximum(0,np.einsum('i,nij,j->n',r,gs,r))

def infer(gs,noise_energy,core,cfg):
    hold=np.arange(len(gs))%4==3
    train=gs[~hold].sum(0);v=gs[hold]
    restricted=fit(train,core,core,cfg['term_rms_min_fraction'])
    wide=fit(train,range(6),core,cfg['term_rms_min_fraction'])
    a=errors(v,restricted);b=errors(v,wide)
    gain=1-b.mean()/max(a.mean(),1e-15)
    gate=bool(gain>cfg['gate_relative_improvement'] and np.mean(b<a)>=2/3 and a.mean()>1.1*noise_energy)
    G=gs.sum(0)
    base=fit(G,core,core,cfg['term_rms_min_fraction'])
    extended=fit(G,range(6),core,cfg['term_rms_min_fraction'])
    return base,extended,gate,dict(gain=float(gain),working_ratio=float(a.mean()/noise_energy),wide_ratio=float(b.mean()/noise_energy),unexplained=bool(b.mean()>cfg['lack_of_fit_noise_ratio']*noise_energy))

def fields(u):
    dx=2*np.pi/u.shape[-1]
    m2,m,p,p2=(np.roll(u,i,-1) for i in (2,1,-1,-2))
    return np.stack([(-m2+16*m-30*u+16*p-p2)/(12*dx**2),
                     (m2*m2-8*m*m+8*p*p-p2*p2)/(24*dx),u,u**3,
                     (m2-8*m+8*p-p2)/(12*dx),u*u],axis=-1)

class Planner:
    def __init__(self,designs,ic):
        self.designs=designs;self.ic=ic;self.f0=fields(ic)
        self.distance=np.sum((designs[:,None]-designs[None,:])**2,axis=2)
    def prediction(self,c):
        # Sensitivities/competition are based on this predicted midpoint step.
        h=.06
        mid=self.ic+h/2*(self.f0@c)
        return self.ic+h*(fields(mid)@c)
    def select(self,method,ids,base,wide,current,gs,core,cfg,random,n):
        left=np.ones(len(self.ic),bool);left[ids]=False
        distance=np.min(self.distance[:,ids],axis=1)
        if method=='dopt_wide':
            columns=[]
            for j in range(6):
                dc=np.eye(6)[j]*1e-5
                columns.append((self.prediction(current+dc)-self.prediction(current-dc))/(2e-5))
            jac=np.stack(columns,axis=-1)
            grams=jac.swapaxes(1,2)@jac
            info=grams[ids].sum(0)+np.eye(6)*1e-6
        elif method=='discrepancy_bed':
            # Cross-fitted discrepancy surface. Separate from the coefficient model.
            holds=np.arange(len(ids))%2==0
            mismatch=np.empty(len(ids))
            for h in (holds,~holds):
                c=fit(gs[~h].sum(0),range(6),core,cfg['term_rms_min_fraction'])
                mismatch[h]=errors(gs[h],c)
            K=np.exp(-self.distance/(2*.55**2))
            cross=K[:,ids]
            solved=np.linalg.solve(K[np.ix_(ids,ids)]+.08*np.eye(len(ids)),cross.T)
            cov=K-cross@solved
            weights=1+np.maximum(solved.T@np.log1p(mismatch/max(np.median(mismatch),1e-12)),0)
        elif method=='ensemble_wide':
            boot=[fit(gs[random.integers(0,len(gs),len(gs))].sum(0),range(6),core,cfg['term_rms_min_fraction']) for _ in range(6)]
            scores=np.var([self.prediction(c) for c in boot],axis=0).mean(1)
        elif method not in ('sobol_wide','maximin_wide','random_adapt'):
            scores=np.mean((self.prediction(wide)-self.prediction(base))**2,axis=1)
        chosen=[];reasons=[]
        for j in range(n):
            if method=='sobol_wide':
                i=np.flatnonzero(left)[0];why='sobol'
            elif method=='random_adapt':
                i=random.choice(np.flatnonzero(left));why='random'
            elif method=='dopt_wide':
                i=np.argmax(np.where(left,np.linalg.slogdet(grams+info)[1],-np.inf))
                info+=grams[i];why='full_library_logdet'
            elif method=='discrepancy_bed':
                scores=(weights@(cov**2))/(np.diag(cov)+.08)
                i=np.argmax(np.where(left,scores,-np.inf))
                cov-=np.outer(cov[:,i],cov[:,i])/(cov[i,i]+.08)
                why='residual_weighted_integrated_variance'
            elif method=='maximin_wide' or (method in ('adaptive','nogate','fixedbase_active') and j%4==3):
                i=np.argmax(np.where(left,distance,-np.inf));why='coverage'
            else:
                # Geometric tie break when both fitted structures coincide.
                use=scores if np.ptp(scores[left])>1e-14 else distance
                i=np.argmax(np.where(left,use,-np.inf))
                why='bootstrap' if method=='ensemble_wide' else ('structure_gap' if use is scores else 'coverage_tie')
            left[i]=False;distance=np.minimum(distance,self.distance[:,i])
            chosen.append(int(i));reasons.append(why)
        return chosen,reasons
