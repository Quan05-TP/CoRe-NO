"""Intervention diagnostics computed after saving and hashing deployed fields.

One fixed map per context, applied to the same three contrasts. This
intentionally uses the held-out quartet structure. It can never feed a
prediction. The diagnostic has no argument accepting a reference field.
"""
from pathlib import Path
import sys,os,time,json
import numpy as np
import torch
from . import dispatch as F
T,I,H,E,C=F.T,F.I,F.H,F.E,F.C


def enter(z):
    a=torch.empty_like(z)
    a[torch.as_tensor(E.shuffled(),device=z.device)]=z
    return a


def project(net,x):
    assert net.scheme=="Inward"and len(x)%4==0
    z,f,_=net.features(x)
    h=net.trunk(z)
    g=net.params(h)
    a,b=net.control(h).chunk(2,2)
    w=(a+.20)*b.sigmoid()
    # Per context, apply its frozen channel to the three perturbations
    # and the original observation, without its static path.
    dv=T.D.contrast(x).repeat_interleave(4,dim=0)
    dx=torch.cat((x[:,None],dv),1)
    field=net.apply_fixed(dx,f,w,g)
    p=net.invert(field,f).mean(1)
    return p.index_select(2,net.core)/40.


def replay(net,x,recorded):
    assert x.shape==(E.SIZE,75)
    shuffled=torch.cat([project(net,v)for v in enter(x).split(512)])
    check=enter(recorded)
    same=shuffled[:,0]
    torch.testing.assert_close(same,check,atol=1.e-5,rtol=5.e-4)
    assert torch.isfinite(shuffled).all()
    err=float((same-check).abs().max())
    return shuffled[:,1:].reshape(-1,4,3,16).contiguous().cpu().numpy(),err


@torch.no_grad()
def audit(home,code,j,device):
    out=F.root(home,code)
    for i,q in enumerate(T.jobs(j)):
        mode,arm,s=q
        if arm!=H.BUS:
            continue
        x=E.masked(home/"deployment25",mode,F.CLOSED)
        for b in T.BUDGETS:
            log=out/(F.key(*q,b)+".json")
            d=json.loads(log.read_bytes())
            assert d["code"]==code and d["arm"]==H.BUS and d["index"]==i and d["slot"]==j
            f=log.with_suffix(".npz")
            assert d["data"]==H.checksum(f)
            state=T.statefile(T.filename(T.root(home,H.TRAIN),*q),b)
            assert H.checksum(state)==d["weights"]
            dest=out/("frozen_"+f.name)
            if dest.exists():
                with np.load(dest,allow_pickle=False)as z:
                    assert str(z["record"])==H.checksum(log)
                continue
            m=F.restore(F.state(state),mode,arm,device)
            with np.load(f,allow_pickle=False)as z:
                action=torch.as_tensor(z["action"][H.FULL:],device=device)
            dx,err=replay(m,torch.as_tensor(x,device=device),action)
            H.dump(dest,value=dx,check=err,record=H.checksum(log))
            print("frozen",mode,b,s,err,H.checksum(dest),flush=True)


@torch.no_grad()
def test():
    torch.set_num_threads(1)
    torch.manual_seed(123)
    for mode in H.MODES:
        data=[torch.randn(42,4,235)*.015 for k in range(3)]
        data[2][:,:,:75]+=.5
        m,_=T.create(mode,H.BUS,data)
        m.eval()
        a=torch.cat(data).flatten(0,1)[:,:75].contiguous()
        p=project(m,a)
        torch.testing.assert_close(p[:,0],C.core(m(a)[1][:,9:169])/40.,atol=.00001,rtol=.0002)
        # A common scalar per measured site repeated over time must not
        # travel through the frozen map, even in different contexts.
        y=a.clone()
        y[::4]=y[1::4]+.22
        y[2::4]=y[3::4]-.08
        v=project(m,y)
        assert float(v[:,1].abs().max())<1.e-5
        print(mode,"diagnostic",p.shape,float(v[:,1].abs().max()))


if __name__=="__main__":
    test()
