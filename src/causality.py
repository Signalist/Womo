from evaluate import *
from observer import *
from world import parameters,generate
from learn import Recurrent
import torch

def check():
    torch.manual_seed(8)
    z=generate('burgers',np.arange(30000,30004))
    for layout in (0,1):
        # Availability per sensor, and common never-measured scoring target.
        assert np.array_equal(z['mask'][:,0,:16].sum(1),z['mask'][:,1,:16].sum(1))
        assert np.array_equal(z['mask'][:,0].any(1),z['mask'][:,1].any(1))
        phys=Physics('burgers')
        class Recorder(Filter):
            def __init__(self):
                super().__init__(phys,4)
                self.record=[]
            def forecast(self,plan):
                v=super().forecast(plan)
                self.record.append(v[0].copy())
                return v
        m1,m2=Recorder(),Recorder()
        rollout(z,layout,m1)
        other={k:v.copy() for k,v in z.items()}
        other['x']+=17
        other['gain'][:]=998
        other['noisy'][~other['mask'][:,layout]]=123
        other['noisy'][:,21:]+=2
        rollout(other,layout,m2)
        assert np.array_equal(m1.record[:21],m2.record[:21])
    for kind in ('gru','context'):
        n=Recurrent(1,kind)
        a=torch.randn(2,14,4)
        hist=torch.randn(2,14,65)
        old=n(hist,a).detach()
        hist[:,8:]=22
        a[:,8:]=33
        assert torch.allclose(old[:,:8],n(hist,a)[:,:8],atol=2e-6)
        a[:,7,1:]=44
        assert torch.allclose(old[:,7,0],n(hist,a)[:,7,0],atol=2e-6)
    return {'hidden_truth_poison':'pass','hidden_values_poison':'pass','future_observation_poison':'pass','neural_prefix':'pass','one_step_action_isolation':'pass','equal_sensor_exposure':'pass'}
if __name__=='__main__':
    Path('results/causality.json').write_text(json.dumps(check(),indent=2))
