"""Cross-check angular scores with direct solves and verify report access."""
import numpy as np
import torch
from alias44 import check,operator_bank as B
from design43 import forward as F,screen as S
from . import dual as J


@torch.no_grad()
def moments(net,x):
    arms=B.geometry()
    g=x[:,:67]
    for k,xyz in enumerate(arms):
        u=torch.cat([g,x[:,67+net.sensor.plan[k]]],1)
        j=torch.full((len(x),),k,dtype=torch.long,device=x.device)
        response,desc=net.image(u,j)
        q,m,h,v=B.C.factors(xyz,noise=(.008,.105),builder=J.laws,variance=True)
        b=(u.double().cpu().numpy()-u[:,:1].double().cpu().numpy())@q
        power=np.einsum('bi,aij,bj->ba',b,v,b,optimize=True)
        logit=-.25*(74.*np.log(power.clip(1.e-44))+m[:,5])
        actions=[]
        for p in range(4):
            idx=m[:,0]==p
            w=B.C.weights(logit[:,idx])
            actions.append(B.C.synth(b,h[idx],w))
        ref=np.stack(actions,1)
        z=response.cpu().numpy()
        assert np.isfinite(z).all()
        scaled=np.sqrt(np.mean((ref-z)**2,axis=-1))/u.std(1,keepdim=True).cpu().numpy().clip(1.e-14)
        print("precision",k,np.percentile(scaled,[50,95,100]),flush=True)
        assert scaled.max()<.005


def run(device="cpu"):
    torch.set_num_threads(1)
    torch.manual_seed(4559)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    a=torch.randn(96,371,device=device)
    x=F.expand(a[:,:83])
    x[:2,F.columns()]=.5
    net=J.Reader(a).to(device)
    t=net.loss(a,None)
    t.backward()
    assert torch.isfinite(t)
    for p in net.parameters():
        if p.grad is not None:assert torch.isfinite(p.grad).all()
    net.eval()
    with torch.no_grad(),B.limited():
        check.observations(net,x)
        moments(net,x[2:24])
        y,j,v=S.predict(net,x)
        assert y[:2].abs().max()<1.e-7
        assert torch.isfinite(v).all()
        print("tests",device,"objective",t.item(),flush=True)


if __name__=="__main__":
    import sys
    run(*sys.argv[1:])
