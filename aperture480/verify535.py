"""Reference equalities, ordering tests and finite backward checks."""
import torch
from decisions535 import geometry,distribute,weights,update,POLICIES,Decision
from contrasts522 import components,cell,image
from fit522 import Pair

def test():
    torch.manual_seed(682143)
    torch.set_num_threads(1)
    d=torch.randn(5,3,32,32,dtype=torch.float64)*.01
    d[0]=0.
    d[1,1]=d[1,2]
    u,diag,G,s=geometry(d)
    e=components(torch.randn(5,1,32,32,dtype=d.dtype)*.03)
    b=cell((e*u).flatten(1,2)).unflatten(1,(3,3))
    adv=(2.*b-diag)/s
    p=distribute(torch.randn_like(b))
    exact=cell((e.squeeze(2)-(u*p.repeat_interleave(8,-1).repeat_interleave(8,-2)).sum(2)).square())
    projected=cell(e.squeeze(2).square())+((p.unsqueeze(2)*p.unsqueeze(3)*G).sum((2,3))-((s*adv+diag)*p).sum(2))
    assert (exact-projected).abs().max()<1.e-12
    prev=None
    for k in range(7):
        p=weights(G,diag,s,adv,'value',k)
        pm=torch.cat([p,1.-p.sum(2,keepdim=True)],2)
        assert p.min()>=0 and pm.min()>=-1.e-12
        assert (p[0]-.25).abs().max()<1.e-12
        f=(p.unsqueeze(2)*p.unsqueeze(3)*G).sum((2,3))-((s*adv+diag)*p).sum(2)
        f=f/s.squeeze(2)+.09*(pm*pm.clamp_min(1.e-30).log()).sum(2)
        if prev is not None:assert (f-prev).max()<1.e-10
        prev=f
    idx=[2,0,1]
    p2=weights(G[:,:,idx][:,:,:,idx],diag[:,:,idx],s,adv[:,:,idx],'value',6)
    assert (p2-p[:,:,idx]).abs().max()<1.e-10
    print('geometry',float((projected-exact).abs().max()),flush=True)
    x=Pair(torch.randn(2,20,256,256,dtype=torch.half)*.07,torch.rand(2,13)).float()
    y=torch.rand(2,256,256)
    for mode in POLICIES:
        net=Decision(mode,8,1)
        with torch.no_grad():
            a=net(x)[0]
            assert torch.equal(a,net.reconstruct(x,1.-y)[0][0])
        loss,err,risk=net.loss(x,y,.018,.015)
        loss.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all()for p in net.parameters())
        assert all(torch.isfinite(z)for z in (a.mean(),loss,risk,err))
        print(mode,round(float(loss),6),flush=True)
    print('decision verified',len(POLICIES),flush=True)
if __name__=='__main__':test()
