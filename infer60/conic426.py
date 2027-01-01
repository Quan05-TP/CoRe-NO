"""Signed radius-time response with finite aperture corrections. Training/validation only."""
from pathlib import Path
import sys,math,numpy as np,torch
import torch.nn.functional as F
from . import locus425 as a,geo419 as g
from .mesh303 import tick
from .registry import ar,save,table
from .report69 import archive
ROOT="conic426a"
LOCK="3d1787020dcd07041849469cf34d0a8b5088dbdc307d904c060413bace2dcff7"
def get(home,i):
    f=home/a.ROOT/"sealed.json"
    assert ar.stamp(f)==LOCK
    path=f.parent/f"map{i}.npz"
    assert ar.stamp(path)==ar.get(f)["records"][i]["sha"]
    with np.load(path,allow_pickle=False)as z:
        return [torch.from_numpy(z[k+"64"]).cuda()for k in ("delay","gain","kernel")]
# Splat on a compact learned radius-time footprint. Same footprint at transpose.
def splat(x,idx,coeff):
    s=x.flatten(1)
    out=x.new_zeros(len(x),len(idx),2048)
    for t in range(coeff.shape[-1]):
        out.scatter_add_(2,(idx+t).expand(len(x),-1,-1),s[:,None]*coeff[None,:,:,t])
    return torch.fft.rfft(out)
def forward(x,idx,coeff,h):
    return torch.fft.irfft(splat(x,idx,coeff)*h,n=2048)[...,:1800]
def adjoint(y,idx,coeff,h):
    s=torch.fft.irfft(torch.fft.rfft(y,n=2048)*h.conj(),n=2048)
    q=0.
    for t in range(coeff.shape[-1]):
        q=q+s.gather(2,(idx+t).expand(len(s),-1,-1))*coeff[None,:,:,t]
    return q
def solve(x,y,idx,coeff):
    num=den=0.
    for p,q in zip(x.split(24),y.split(24)):
        s=splat(p,idx,coeff)
        u=torch.fft.rfft(q,n=2048)
        num=num+(u*s.conj()).sum(0)
        den=den+s.abs().square().sum(0)
    return num/den.clamp_min(1.e-13)
def loss(x,y,idx,c,h):
    z=torch.cat([forward(u,idx,c,h)for u in x.split(24)])
    return float(((z-y).flatten(1).norm(dim=1)/y.flatten(1).norm(dim=1)).mean())
def fit(root,home,i):
    t=tick()
    x,y=g.load(home)
    q,w=g.load(home,"val")
    y=y[:,8*i:8*i+8].contiguous();w=w[:,8*i:8*i+8].contiguous()
    d0,a0,h=get(home,i)
    length=8
    idx=d0.floor().long().clamp(4,1790)-3
    grid=torch.arange(length,device="cuda")
    fixed=a0[:,:,None]*(1.-(d0[:,:,None]-idx[:,:,None]-grid).abs()).relu()
    p=torch.zeros_like(fixed,requires_grad=True)
    opt=torch.optim.Adam([p],lr=.018)
    rng=torch.Generator(device="cuda").manual_seed(14531)
    rows=[]
    def weights():return fixed+a0[...,None]*p
    for j in range(1,1601):
        c=weights()
        if j%80==1:
            ix=torch.randint(len(x),(128,),device="cuda",generator=rng)
            h=solve(x[ix],y[ix],idx,c.detach())
        ix=torch.randint(len(x),(24,),device="cuda",generator=rng)
        z=forward(x[ix],idx,c,h)
        err=(z-y[ix]).square().mean()/y[ix].square().mean()
        opt.zero_grad(set_to_none=True)
        (err+.004*p.square().mean()).backward()
        opt.param_groups[0]["lr"]=.018*(.11+.445*(1+math.cos(math.pi*j/1600)))
        opt.step()
        if j in (80,400,800,1600):
            c=weights().detach()
            h=solve(x,y,idx,c)
            r=loss(x[:130],y[:130],idx,c,h);s=loss(q,w,idx,c,h)
            print("step",i,j,r,s,round(tick()-t,1),flush=True)
            rows.append(dict(group=i,step=j,train=r,val=s,seconds=tick()-t))
    u=torch.randn(3,8,1800,dtype=torch.float64,device="cuda",generator=rng)
    v=x[:3].double()
    left=(forward(v,idx,c.double(),h.cdouble())*u).sum()
    right=(adjoint(u,idx,c.double(),h.cdouble()).sum(1)*v.flatten(1)).sum()
    gap=float((left-right).abs()/left.abs().clamp_min(1.))
    assert gap<1e-8
    tag=save(root/f"map{i}.npz",idx=idx.cpu().numpy(),coef=c.cpu().numpy(),h=h.cpu().numpy())
    ar.put(root/f"r{i}.json",dict(rows=rows,adjoint=gap,sha=tag))
    print("end",i,gap,round(tick()-t,3),flush=True)
def summary(root,home):
    rows=[ar.get(root/f"r{i}.json")for i in range(4)]
    for i,r in enumerate(rows):
        assert ar.stamp(root/f"map{i}.npz")==r["sha"]
        print(i,[round(v["val"],5)for v in r["rows"]])
    table(root/"validation.csv",[z for r in rows for z in r["rows"]])
    ar.put(root/"sealed.json",dict(initial=LOCK,records=rows))
    print("locked",ar.stamp(root/"sealed.json"))
    archive(home,root,["validation.csv","sealed.json"],"pack426_")
if __name__=="__main__":
    root,home,job=Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3]
    assert root.name==ROOT
    if job=="summary":summary(root,home)
    else:fit(root,home,int(job))
