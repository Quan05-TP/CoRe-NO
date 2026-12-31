"""Numerical and access-pattern checks. Uses synthetic data only."""
from pathlib import Path
import numpy as np,torch,sys
from . import inputs83 as ip,transfer83 as tr,review83 as rev,recover80 as r
from .registry import table


def test(dest,device):
    torch.manual_seed(830093)
    torch.set_num_threads(3 if device=="cpu"else 1)
    a=[]
    for g in (14,4):
        h,x,y,v,_=r.render(1,g,device,"Travel",count=16)
        q=x[:,0]
        t=ip.rows(h,q,g,y[:,0])
        a.append(t)
        assert torch.isfinite(t).all()
        flip=ip.rows(-h,-q,g,-y[:,0])
        # Test causality even if later requests or unrevealed y change.
        many,scale=rev.prepare(h,torch.stack((q,2*q.roll(1,0),q,q*.25),1),g)
        torch.testing.assert_close(many[:,0],t[:,:ip.FEAT],atol=2.e-6,rtol=5.e-5)
        torch.testing.assert_close(many[:,2],many[:,0],atol=1.e-7,rtol=5.e-6)
        changed=ip.rows(h,q,g,y[:,0]*17.+7)
        assert torch.equal(changed[:,:ip.FEAT],t[:,:ip.FEAT])
        out=ip.rows(h*0,q*0,g,y[:,0]*0)
        assert torch.isfinite(out).all()
        with torch.no_grad():
            group={k:tr.make(k).to(device).eval()for k in tr.ARMS}
            u=rev.runset(group,many,scale)
            assert u.isfinite().all()and u.shape==(len(h),4,12,16)
            for k,net in group.items():
                raw=lambda t:net(t[:,:ip.FEAT])
                torch.testing.assert_close(raw(t),-raw(flip),atol=1.e-6,rtol=1.e-5)
                assert raw(out).abs().max()<1.e-6
        print("passed",g,list(u.shape))
    a=torch.cat(a)
    records=[]
    for k in tr.ARMS:
        torch.manual_seed(8359821)
        net=tr.make(k).to(device)
        opt=torch.optim.AdamW(net.parameters(),lr=.00054)
        active={n:torch.zeros_like(t,dtype=torch.bool)for n,t in net.named_parameters()}
        for j in range(16):
            opt.zero_grad(set_to_none=True)
            err=ip.loss(net,a,None)
            if j==0:initial=err.item()
            err.backward()
            for n,v in net.named_parameters():
                assert v.grad is not None and torch.isfinite(v.grad).all()
                active[n]|=v.grad!=0.
            opt.step()
        cnt=sum(int(t.sum())for t in active.values())
        size=sum(v.numel()for v in net.parameters())
        print(k,size,cnt,round(initial,6),round(err.item(),6))
        for n,v in active.items():
            if not v.all():print("idle",n,int((~v).sum()))
        assert cnt==size and np.isfinite(err.item())
        records.append(dict(arm=k,parameters=size,active=cnt,initial=initial,final=err.item()))
    table(dest/"checks.csv",records)


if __name__=="__main__":
    job,_,device=sys.argv[1:]
    test(Path(job),device)
