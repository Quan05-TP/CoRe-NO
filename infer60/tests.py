"""Small algebra and symmetry checks. Run these on the supercomputer."""
from pathlib import Path
import sys, time
import numpy as np
import torch
from reach53.aperture import design,GAPS,CORE
from reach53.budget import configure
from .pencil import conditional,moment,observation,contrasts,dictionary,Pencil
from .solver import ARMS,PRIMARY,Resolve,risk_path,stationary,monotone
from .fit import model,objective


def analytic():
    rng=np.random.default_rng(303)
    x=rng.normal(size=(12,2))
    for s in dictionary():
        b,c,h=moment(x,*s)
        eig=np.linalg.eigvalsh(np.block([[b,c.T],[c,h]])).min()
        assert eig>-1.e-8 and np.allclose(np.diag(h),1.),(s,eig)
    for g in GAPS:
        for z in design(g):
            x,q,op=observation(z)
            assert np.allclose(q@np.ones(len(x)),0.) and np.allclose(q@q.T,np.eye(len(q)))
            for spec in list(dictionary())[::4]:
                pair,info=conditional(x,q,spec,"main")
                assert -.001<info[2]<=info[3]+.000001 and np.isfinite(pair).all()
    t=torch.tensor([0.,.5,1.,2.])
    deriv=torch.tensor([[-1.,-.5,0.,.4],[0.,0.,.5,1.],[-.2,-.2,-.2,-.2],[-.5,.5,1.,1.]])
    assert torch.allclose(stationary(deriv,t).flatten(),torch.tensor([1.,0.,2.,.25]))
    axis=torch.arange(16,dtype=torch.float64)[None]-7.5
    ray=axis/axis.square().mean().sqrt()
    label=ray+.5*ray.roll(1,1)
    m=torch.ones(1,1)
    grad=risk_path(label,ray,m,t)
    r=ray[:,None]*t[None,:,None]-label[:,None]
    def cost(x):return x.square().mean(-1).sqrt()
    numeric=(cost(r+1.e-5*ray[:,None])-cost(r-1.e-5*ray[:,None]))/2.e-5
    assert torch.allclose(numeric,grad,atol=1.e-5) and (grad.diff(dim=1)>=0).all()
    assert torch.allclose(risk_path(0*ray,ray,m,t),torch.ones_like(grad))
    print("analytic pass",flush=True)


def verify(name,device):
    torch.manual_seed(2703)
    start=time.monotonic()
    net=model(name).to(device)
    assert isinstance(net,Resolve)
    p=torch.randn(72,77,device=device)
    p[:,75]=torch.arange(72,device=device)%18
    p[:,76]=.1
    with torch.no_grad():
        state=net.path(p)
        assert all(torch.isfinite(x).all()for x in state.values())
        out=net(p)
        assert out.shape==(len(p),16)
        assert (state["derivative"].diff(dim=1)>=-1.e-6).all()
        assert torch.allclose(state["weights"].sum(1),torch.ones(len(p),device=device),atol=1.e-5)
        q=p.clone()
        q[:,:75]=-2*p[:,:75]
        assert torch.allclose(net(q),-2*out,rtol=.0002,atol=.00001)
        q[:,:75]=3.75
        assert net(q).abs().max()<1.e-9
        q[:,:75]=p[:,:75]+1.
        assert torch.allclose(net(q),out,rtol=.002,atol=.0004)
    labels=torch.randn(72,16,device=device)
    labels[:5]=0.
    loss=objective(net,torch.cat([p,labels],1))
    loss.backward()
    finite=[torch.isfinite(t.grad).all()for t in net.parameters()if t.grad is not None]
    assert torch.isfinite(loss) and len(finite)>10 and torch.stack(finite).all()
    print("unit",name,len(net.pencil.specs),len(finite),round(time.monotonic()-start,2),flush=True)


if __name__=="__main__":
    configure()
    analytic()
    for name in sys.argv[1:] or ARMS:verify(name,"cpu")
    print("checks complete",flush=True)
