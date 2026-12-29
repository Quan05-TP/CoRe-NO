"""Independent decision algebra, pairing, shape and gradient checks."""
import torch,sys
from reach53.budget import configure
from reach53.aperture_source import WIDTH
from reach53.frontier_policy import trial
from reach53.horizon_policy import norm
from .train_policy import labels
from .decision import (N,model,objective,TAIL,METHODS,ORDERS,MAIN,measure,virtual,decide,
                       outcomes,LENGTH)


def main(device):
    configure()
    torch.manual_seed(992608)
    n=128
    assert WIDTH==333
    print("labels",len(labels(device)),flush=True)
    p=torch.randn(n,WIDTH,device=device)
    p[:,27]=torch.arange(n,device=device)%3
    p[:,28]=.4
    f=torch.randn(n,N,16,dtype=torch.double,device=device)
    f[1]=f[1,0].clone()
    y=p[:,-16:].double()
    center=f.mean(1,True)
    y[0]=center[0,0]
    parts,gain=measure(y,f,center)
    a,b,c=parts.unbind(2)
    assert (b>=0).all() and torch.allclose(parts.sum(2),norm(f-center),atol=1.e-11)
    assert torch.allclose(c-a-b,gain,atol=1.e-11)
    assert torch.allclose(c-a-b,norm(y[:,None]-center)-norm(f-y[:,None]),atol=1.e-11)
    groups=(torch.arange(n,device=device)%4).float()
    z=torch.cat([p[:,:LENGTH],groups[:,None],outcomes(p,f)],1)
    assert z.shape==(n,TAIL+6*N)
    class Known:
        def __call__(self,q):
            return f[torch.arange(n,device=device),q[:,75].long()%N]
    assert torch.equal(z[:,LENGTH+1:TAIL],trial(p,Known()))
    risk=z[:,TAIL-N:TAIL]
    for arm in (MAIN,"NoBend","OneOrigin"):
        pred=virtual(z,arm)
        g=2*pred[:,:,2]-pred.sum(2)+risk
        assert (g-g.mean(1,True)).abs().max()<1.e-5
    models={}
    for name in METHODS:
        net=model(name).to(device)
        loss=objective(net,z)
        loss.backward()
        assert torch.isfinite(loss) and all(torch.isfinite(p.grad).all()
                                            for p in net.parameters() if p.grad is not None)
        models[name]=net.eval()
        print("check",name,round(float(loss),5),flush=True)
    act,stats=decide(models,p[:,:LENGTH].clone(),torch.arange(3,device=device))
    assert act.shape==(n,len(ORDERS)) and stats.shape==(n,2,N)
    assert torch.equal(act[:,-1],p[:,27].long())
    assert torch.equal(act[:,-7:-1],torch.arange(6,device=device).expand(n,-1))
    print("decision pass",len(METHODS),len(ORDERS),flush=True)


if __name__=="__main__":main(sys.argv[1]if len(sys.argv)>1 else "cpu")
