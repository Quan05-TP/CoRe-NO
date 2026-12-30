"""Development only. Test the shared-response kernel on previously scored panels."""
import sys, time
from pathlib import Path
import numpy as np
import torch
from . import physical73 as k,probe73 as dev
from .registry import table,ar
from .report69 import archive
from reach53.budget import configure

NAMES=("SelfScale","AKR","NoDispersion","Unconditional","Zero","Posterior","Pure","Blend","Spread","Fused","Mode","Spatial")
RULES=("Uniform","Best","Worst","Decision","Genie","Pooled","Pilot","Variance","H53Low","Thin")


@torch.no_grad()
def check(g,device):
    p=k.bank(g,-1,device)
    x=torch.randn((2,3,27),device=device).double()
    h=torch.zeros(2,1,k.K,device=device).double()
    for a in range(6):
        u=k.bank(g,a,device)
        torch.testing.assert_close(u.share,p.full[:,:16,:16],rtol=1.e-10,atol=1.e-11)
        packet=torch.cat((x,torch.randn((2,3,48),device=device)),dim=-1)
        torch.testing.assert_close(p.contrasts(x),u.contrasts(packet)[...,:16])
        y=k.apply(g,a,packet,h)[0]
        y2=k.apply(g,a,packet*(-2.)+1.,h)[0]
        torch.testing.assert_close(y2,-2*y,rtol=3.e-6,atol=1.e-7)
    d,w=k.decide(g,x,h,details=True)
    assert torch.isfinite(d).all()
    assert (d[...,0]-d[...,1]).min()>-1.e-8 and (d[...,0]-d[...,4]).max()<1.e-8
    print("checked",g,float(d[...,0].mean()),flush=True)


def basis(g,a,v,h,net,control):
    shape=(*v.shape[:-1],16)
    f=dev.b.ex.packets(net,v,g,a).double()
    akr=dev.b.ex.krige(v,g,a).double()
    old=control.adjust(v.flatten(0,1),f.flatten(0,1),a)[0]
    m,n=[old[:,dev.old.READERS.index(t)].view_as(f).double()for t in ("NoDispersion","Unconditional")]
    z=k.bank(g,a,v.device)
    _,s,p,r=z.evidence(v)
    var=r*z.left
    w=k.arguments(s,z.lp,h)
    mean=k.median(p,var,w)
    none=k.median(p,var,k.arguments(s,z.lp,h,weight=0.))
    blend=(w[...,None]*p).sum(-2)
    wide=k.median(p,var,k.arguments(s,z.lp,h,tau=.24))
    mode=p.gather(-2,w.argmax(-1)[...,None,None].expand(*v.shape[:-1],1,16)).squeeze(-2)
    static=(z.family[:,:5].sum(1)>0)
    spatial=k.median(p,var,k.arguments(s,z.lp.masked_fill(~static,-torch.inf),h))
    u=[f,akr,m,n,torch.zeros_like(f),mean,none,blend,wide,.5*(mean+k.e.ctr(f)),mode,spatial]
    assert len(u)==len(NAMES)
    return torch.stack(u,-2)


def trial(g,h,pilot,q,y,net,control):
    x,_=dev.b.data.gather(h,g)
    context=k.context(g,x)
    a=k.decide(g,pilot,context,details=True)[0]
    p=k.decide(g,pilot,context,weight=0.)
    old=control.decide(pilot.flatten(0,1))[0][:,4].view_as(p)
    b=a[...,1].argmin(-1)
    c=a[...,2].argmin(-1)
    picked=a[...,0].argmin(-1)
    exp=a[...,5].argmin(-1)
    low=(a[...,0]*.1+a[...,1]*.9).argmin(-1)
    err=[]
    for j in range(6):
        pred=basis(g,j,q[:,:,j].contiguous(),context,net,control)
        err.append(k.rms(k.e.ctr(pred-y[:,:,None])))
    err=torch.stack(err,-1)
    assert torch.isfinite(err).all()
    def select(code):
        return err.gather(-1,code[...,None,None].expand(*err.shape[:-1],1)).squeeze(-1)
    rr=[err.mean(-1),err.amin(-1),err.amax(-1),*[select(z)for z in (picked,b,c,p,exp,old,low)]]
    assert len(rr)==len(RULES)
    t=torch.cat((err,torch.stack(rr,-1)),-1).sum((0,1))
    return t.cpu().numpy()


@torch.no_grad()
def run(home,i,job):
    configure()
    for g in (14,4):check(g,"cuda")
    inv=dev.b.identities(home)
    anchor=dev.b.replay.old_model(home,i,"SelfScale","fixed","cuda")
    plans=[(p,g)for p in dev.LABELED for g in dev.sims.GAPS]
    results=[]
    for p,g in plans[i::8]:
        start=time.monotonic()
        h,pilot,q,t=dev.data(home,inv,p,g)
        old=dev.old.Continue(g,"cuda",multiple=False)
        rows=[]
        for j in range(0,len(h),max(1,512//len(pilot[0]))):
            cut=slice(j,j+max(1,512//len(pilot[0])))
            rows.append(trial(g,h[cut],pilot[cut],q[cut],t[cut],anchor,old))
        r=np.stack(rows).sum(0)
        r/=r[NAMES.index("Zero"),0]
        assert np.allclose(r[4],1.)
        for name,row in zip(NAMES,r):
            for view,x in zip(dev.b.NAMES+RULES,row):
                results.append(dict(slot=i,panel=p,gap=g,method=name,view=view,center=x))
        print("complete",i,p,g,len(h),round(time.monotonic()-start,3),flush=True)
    table(home/job/(str(i)+".csv"),results)
    print("end",i,flush=True)


def collect(home,job):
    from .report import read
    vals=[r for j in dev.SLOTS for r in read(home/job/(str(j)+".csv"))]
    assert len(vals)==len(dev.LABELED)*2*(len(RULES)+6)*len(NAMES)
    for g in (14,4):
        print("gap",g,*NAMES,"decision","h53low",flush=True)
        for p in dev.LABELED:
            v={(r["method"],r["view"]):float(r["center"])for r in vals
               if int(r["gap"])==g and r["panel"]==p}
            print(p,*[round(v[m,"Uniform"],4)for m in NAMES],
                  *[round(v["Posterior",key],4)for key in ("Decision","H53Low")],flush=True)
    root=home/job/"tables"
    table(root/"diagnostic.csv",vals)
    archive(home,root,["diagnostic.csv"],"physical73_")


if __name__=="__main__":
    job,i,path=sys.argv[1:]
    if i=="collect":collect(Path(path),job)
    else:run(Path(path),int(i),job)
