"""Exterior, orientation and sign tests for local recovery."""
from pathlib import Path
import torch,sys
from . import reader117 as x,current117 as m,review117 as r
from .registry import ar,table


def batch(home):
    old=home/x.anchor.tr.CACHE/"0"
    stage=home/x.anchor.ROOT/"0"
    items=[]
    for j in (0,13,24,43):
        a=ar.get(old/"choice.json")[j]
        b=ar.get(stage/f"choice_{j}.json")
        items.append(x.chunk(j,old,stage,a,b,"cpu")[:16])
    return torch.cat(items)


def check(home,dest):
    torch.set_num_threads(1)
    torch.manual_seed(11665)
    records=[]
    def bound(name,t,lim=1.e-5):
        val=float(t.abs().max())
        print(name,val,flush=True)
        assert torch.isfinite(t).all()and val<=lim
        records.append(dict(test=name,maximum=val,threshold=lim))
    rows=batch(home)
    inputs=x.pair(rows)[0][:,0,:x.F]
    a,b,M=m.transitions()
    assert (a//5==b//5).all()
    assert (M>0).sum()==36
    bound("mass",M.sum(-1)-1.)
    # Linear progression in each corner with arbitrary intercept and
    # common increment. Recover the exact complex scale of this change.
    d=3
    u=torch.randn((128,2,1,d*2),dtype=torch.double)
    param=torch.randn_like(u)
    z=u.expand(-1,-1,20,-1)
    init=torch.randn((128,2,4,1,d*2),dtype=torch.double)
    ramp=(init+torch.arange(5,dtype=torch.double)[:,None]*m.apply(u,param).unsqueeze(2)).flatten(2,3)
    pred,stats=m.signed_fit(z,z,ramp,u,a,b,M.double()/M.double().sum(-1,True),0.,-1.,0.)
    bound("affine",pred-m.apply(u,param),1.e-9)
    time=torch.arange(20).view(4,5).flip(1).flatten()
    v=m.signed_fit(z,z,ramp[:,:,time],u,a,b,M.double()/M.double().sum(-1,True),0.,-1.,0.)[0]
    bound("affine_reverse",pred+v,1.e-9)
    P=inputs.shape[1]
    assert P==x.F
    nparam=set()
    for k in m.ARMS:
        torch.manual_seed(12124)
        net=m.make(k)
        nparam.add(sum(p.numel()for p in net.parameters()))
        loss=x.loss(net,rows,0.)
        loss.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all()for p in net.parameters())
        with torch.no_grad():
            z,s,d,c,v=net(inputs,True)
            bound(k+"_decompose",z-s-d)
            bound(k+"_batch",torch.cat([net(v0)for v0 in inputs.split(11)])-z)
            bound(k+"_center",z.mean(-1))
            obs,ctx,src,truth,h,anchor=x.read(inputs)
            reverse=torch.cat((torch.cat((obs[:,time],ctx[:,time],src[:,time].flatten(2)),-1).flatten(1),
               truth[:,time].flatten(1),torch.cat((obs[:,20],ctx[:,20],src[:,20].flatten(1)),-1),
               h[:,time].flatten(1),anchor[:,torch.cat((time,torch.tensor([20])))].flatten(1)),1)
            zr,sr,dr,cr,vr=net(reverse,True)
            if k not in ("Permuted117","Even117","Attention117"):
                bound(k+"_sign",d+dr)
                bound(k+"_fixed",s-sr)
                bound(k+"_checks",c-cr)
            if k in ("Even117","Attention117","State117"):bound(k+"_even",zr-z)
            if k=="Current117":
                assert d.norm()>0.
                intervention=r.interventions(net,inputs)
                bound(k+"_reverse",intervention[0]-zr)
                bound(k+"_restore",net(inputs)-z)
                bound(k+"_frozen",intervention[4]-s)
            if k in ("Even117","Permuted117"):
                bound(k+"_matched",z-intervention[1 if k=="Even117"else 2])
            if k=="State117":bound(k+"_disabled",d,0.)
    assert len(nparam)==1
    print("settings",nparam,flush=True)
    table(dest/"checks.csv",records)
    print("end",len(records),flush=True)


if __name__=="__main__":
    dest,home=sys.argv[1:]
    check(Path(home),Path(dest))
