"""Learn each travel surface and temporal response from training pairs. No test measurement."""
from pathlib import Path
import sys,math,numpy as np,torch
from torch.nn import functional as F
from .registry import ar,table,save
from .mesh303 import tick
from . import geo419 as g
from .report69 import archive
ROOT="locus425a"
LOCK="9f6c12b25ef700e124969b59e8e0ebbd93c25a240c5cce63fda8780f460ff20b"
def field(home,i):
    path=home/g.ROOT/"sealed.json"
    assert ar.stamp(path)==LOCK
    f=path.parent/f"angles{i}.npz"
    assert ar.get(path)["files"][i]==ar.stamp(f)
    with np.load(f,allow_pickle=False)as z:m=torch.from_numpy(z["param"]).cuda().float()
    u=torch.arange(128,device="cuda")-63.5
    u,v=torch.meshgrid(u,u,indexing="ij")
    basis=torch.stack([u*0+1,u,v,(u.square()+v.square())/100]).flatten(1)
    return (m[:,:4]@basis).clamp_min(20).sqrt()
def splat(x,delay,gain):
    d=delay.clamp(3.,1796.)
    n=d.floor().long()
    frac=d-n
    vals=gain[None]*x.flatten(1)[:,None,:]
    z=x.new_zeros(len(x),len(d),2048)
    z.scatter_add_(2,n.expand(len(x),-1,-1),vals*(1-frac))
    z.scatter_add_(2,(n+1).expand(len(x),-1,-1),vals*frac)
    return torch.fft.rfft(z)
def solve(x,y,d,a):
    num=den=0.
    for p,q in zip(x.split(32),y.split(32)):
        s=splat(p,d,a)
        u=torch.fft.rfft(q,n=2048)
        num=num+(u*s.conj()).sum(0)
        den=den+s.abs().square().sum(0)
    return num/den.clamp_min(1.e-14)
def forward(x,d,a,h):
    return torch.fft.irfft(splat(x,d,a)*h,n=2048)[...,:1800]
def adjoint(y,d,a,h):
    s=torch.fft.irfft(torch.fft.rfft(y,n=2048)*h.conj(),n=2048)
    t=d.clamp(3.,1796.)
    n=t.floor().long()
    f=t-n
    k=n.expand(len(y),-1,-1)
    return a[None]*((1.-f)*s.gather(2,k)+f*s.gather(2,k+1))
def loss(x,y,d,a,h):
    z=torch.cat([forward(p,d,a,h)for p in x.split(40)])
    return ((z-y).flatten(1).norm(dim=1)/y.flatten(1).norm(dim=1)).mean().item()
def fit(root,home,i):
    torch.backends.cuda.matmul.allow_tf32=False
    t=tick()
    x,y=g.load(home)
    q,w=g.load(home,"val")
    y=y[:,8*i:8*i+8].contiguous()
    w=w[:,8*i:8*i+8].contiguous()
    d0=field(home,i)
    a0=(600./d0.clamp_min(70.)).sqrt()
    h=solve(x,y,d0,a0)
    initial=loss(q,w,d0,a0,h)
    rows=[dict(i=i,depth=0,start=initial,train=loss(x[:128],y[:128],d0,a0,h),test=initial,seconds=tick()-t)]
    print("initial",i,initial,flush=True)
    data=dict(initial=d0,amplitude=a0,transfer=h)
    rand=torch.Generator(device="cuda").manual_seed(711088)
    for size,n,lr in ((3,360,.060),(8,240,.040),(24,240,.030),(64,300,.020)):
        update=torch.zeros(8,2,size,size,device="cuda",requires_grad=True)
        opt=torch.optim.Adam([update],lr=lr)
        def params():
            r=F.interpolate(update,size=128,mode="bicubic",align_corners=True).flatten(2)
            shift=r[:,0]-r[:,0].mean(1,keepdim=True)
            scale=r[:,1]-r[:,1].mean(1,keepdim=True)
            return d0+shift,a0*(scale*.18).clamp(-1.,1.).exp()
        for j in range(n):
            d,a=params()
            if j%30==0:
                idx=torch.randint(len(x),(160,),device="cuda",generator=rand)
                h=solve(x[idx],y[idx],d.detach(),a.detach())
            ix=torch.randint(len(x),(24,),device="cuda",generator=rand)
            yh=forward(x[ix],d,a,h)
            z=y[ix]
            err=(z-yh).square().mean()/z.square().mean()
            tv=sum(torch.diff(update,dim=k).square().mean()for k in (2,3))
            opt.zero_grad(set_to_none=True)
            (err+tv*.0002+update.square().mean()*.00008).backward()
            opt.param_groups[0]["lr"]=lr*(.15+.425*(1.+math.cos(math.pi*j/n)))
            opt.step()
        d0,a0=[r.detach()for r in params()]
        h=solve(x,y,d0,a0)
        test=loss(q,w,d0,a0,h)
        train=loss(x[:128],y[:128],d0,a0,h)
        rows.append(dict(i=i,depth=size,start=initial,train=train,test=test,seconds=tick()-t))
        print("scale",size,round(train,6),round(test,6),round(tick()-t,2),flush=True)
        for name,v in (("delay",d0),("gain",a0),("kernel",h)):data[name+str(size)]=v
    # Numeric adjoint check at a nearby training support.
    zz=torch.randn(3,8,1800,generator=rand,device="cuda",dtype=torch.float64)
    xx=x[:3].double()
    left=(forward(xx,d0.double(),a0.double(),h.cdouble())*zz).sum()
    right=(adjoint(zz,d0.double(),a0.double(),h.cdouble()).sum(1)*xx.flatten(1)).sum()
    gap=float((left-right).abs()/left.abs().clamp_min(1.))
    assert gap<1.e-8
    sha=save(root/f"map{i}.npz",**{k:v.cpu().numpy()for k,v in data.items()})
    ar.put(root/f"r{i}.json",dict(rows=rows,adjoint=gap,sha=sha))
    print("end",i,gap,round(tick()-t,2),flush=True)
def summary(root,home):
    records=[ar.get(root/f"r{i}.json")for i in range(4)]
    for i,r in enumerate(records):
        assert r["sha"]==ar.stamp(root/f"map{i}.npz")
        print(i,[round(z["test"],6)for z in r["rows"]])
    table(root/"validation.csv",[z for r in records for z in r["rows"]])
    ar.put(root/"sealed.json",dict(geometry=LOCK,records=records))
    print("locked",ar.stamp(root/"sealed.json"))
    archive(home,root,["validation.csv","sealed.json"],"pack425_")
if __name__=="__main__":
    root,home,job=Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3]
    assert root.name==ROOT
    if job=="summary":summary(root,home)
    else:fit(root,home,int(job))
