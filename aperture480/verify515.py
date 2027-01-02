"""Exercise the iterative and sensor networks on CPU before allocating GPUs."""
import torch
from spectral import Resolver
from unroll515 import Learned,Inverse,Pair
from structure514 import objectives

def check():
    torch.manual_seed(33159)
    torch.set_num_threads(1)
    A=torch.randn(64*3,65536)/256.
    op=Resolver(A,A*.975,0.,1.)
    v=torch.randn(2,len(A))
    targets=torch.rand(2,256,256)
    hist=torch.rand(2,4,256,256)
    x=Pair(hist,v)
    args=x[torch.arange(2)].float()
    assert x.device==targets.device and len(x)==len(targets)
    import train514
    import time
    train514.tick=time.perf_counter
    from train514 import learn,evaluate
    demo=Inverse(op,'lpd',1.,8,2)
    r=learn(demo,x,targets,32719,steps=2,batch=2)
    metrics,_=evaluate(demo,x,targets,hist[:,2],batch=2)
    assert r['steps']==2 and len(metrics['relative'])==2
    for arm in ('lpd','corrected','plpd','modl','primal','learned'):
        net=Learned(8)if arm=='learned' else Inverse(op,arm,1.,8,3)
        y=net(torch.randn(2,8*64) if arm=='learned' else args)
        assert y[0].shape==targets.shape
        obj,_,_=objectives(y,targets)
        obj.backward()
        assert torch.isfinite(obj)
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
        print(arm,'ok',float(obj),flush=True)
    print('verified',flush=True)

if __name__=='__main__':check()
