"""Joint pressure inversion. Every development run reads only source train/dev."""
import sys,time,math
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .linear348 import load,warm,resize,reduce,right,expand
from .cache350 import STAGE as FEATURES
from .registry import ar,save,table
from .report69 import archive
from .mesh303 import tick
SEAL="34db8e5af7d54ba1ad6977d60f7bd6c785d4cee3b463126b2f675bd404293837"
ROOT="net351a"
KINDS=("Free","Range","Locked","Split","UNet","FNO","RawUNet","RawFNO")
def read(home,s,m):
    f=home/FEATURES/"sealed.json"
    assert ar.stamp(f)==SEAL and s in ("train","dev")
    z=ar.get(f)["features"]
    info=z[m+3*(s=="dev")]
    p=f.parent/info["path"]
    assert ar.stamp(p)==info["sha"]
    with np.load(p,allow_pickle=False)as g:
        v=torch.from_numpy(g["f"]).cuda()
        h=torch.from_numpy(g["diag"]).cuda()
        u=torch.from_numpy(g["u"]).cuda()
    x=load(home,m,s,"x")/z[m]["x_rms"]
    y=load(home,m,s,"y")
    return v,h,u,x,y
def get_batches(d,ix):
    v,h,u,x,y=d
    return v[ix].float(),h[ix//(len(v)//len(h))],u[ix],x[ix],y[ix]
def pack(a):return F.pixel_unshuffle(a.reshape(len(a),-1,128,128),2)
def unpack(a):return F.pixel_shuffle(a,2).flatten(1)
def conv(i,o,k=3):return nn.Conv2d(i,o,k,padding=k//2)
def double(i,o):return nn.Sequential(conv(i,o),nn.SiLU(),conv(o,o),nn.SiLU())

class UNet(nn.Module):
    def __init__(self,c,w=20):
        super().__init__()
        self.a=double(c,w)
        self.b=double(w,w*2)
        self.c=double(w*2,w*4)
        self.d=double(w*6,w*2)
        self.e=double(w*3,w)
        self.out=conv(w,4,1)
    def forward(self,z):
        a=self.a(z)
        b=self.b(F.avg_pool2d(a,2))
        c=self.c(F.avg_pool2d(b,2))
        d=self.d(torch.cat([b,F.interpolate(c,scale_factor=2)],1))
        return self.out(self.e(torch.cat([a,F.interpolate(d,scale_factor=2)],1)))

class Fourier(nn.Module):
    def __init__(self,w,k=8):
        super().__init__()
        self.k=k
        self.mix=nn.Parameter(torch.randn(2*k,k,w,w,2)/(w**.5*2.))
        self.skip=conv(w,w,1)
    def forward(self,z):
        k=self.k
        x=torch.fft.rfft2(z.contiguous())
        x=torch.cat([x[:,:,:k,:k],x[:,:,-k:,:k]],2)
        x=torch.einsum("bchw,hwcd->bdhw",x,torch.view_as_complex(self.mix))
        x=F.pad(x,(0,z.shape[-1]//2+1-k,0,0))
        x=torch.cat([F.pad(x[:,:,:k],(0,0,0,z.shape[-2]-2*k)),x[:,:,k:]],2)
        return self.skip(z)+torch.fft.irfft2(x,s=z.shape[-2:])

class FNO(nn.Sequential):
    def __init__(self,c,w=14):
        super().__init__(conv(c,w,1),Fourier(w),nn.GELU(),Fourier(w),nn.GELU(),
                         Fourier(w),nn.GELU(),Fourier(w),conv(w,32,1),nn.GELU(),conv(32,4,1))

class Unit(nn.Module):
    def __init__(self,w):
        super().__init__()
        self.layer=nn.Sequential(conv(w,w),nn.SiLU(),conv(w,w))
    def forward(self,z):return z+.25*self.layer(z)
class Local(nn.Sequential):
    def __init__(self,c,w=40):
        super().__init__(conv(c,w),*[Unit(w)for _ in range(6)],nn.SiLU(),conv(w,4))

class Net(nn.Module):
    def __init__(self,kind):
        super().__init__()
        self.kind=kind
        raw=kind.startswith("Raw")
        c=6 if raw else 20
        self.z=UNet(c)if kind.endswith("UNet")else FNO(c)if kind.endswith("FNO")else Local(c)
        r=resize()
        self.register_buffer("R",r.float())
        self.register_buffer("D",right(r).float())
        t=torch.linspace(-1.,1.,64,device="cuda")
        self.register_buffer("grid",torch.stack(torch.meshgrid(t,t,indexing="ij"))[None])
    def forward(self,v,h,u,x):
        coord=self.grid.expand(len(x),-1,-1,-1)
        if self.kind.startswith("Raw"):
            return unpack(self.z(torch.cat([pack(x),coord],1)))
        anchor=v[:,0].flatten(1)
        aux=torch.cat((pack(v),h[:,None],u.view(-1,1,64,64),coord),1)
        d=unpack(self.z(aux))*.15
        if self.kind in ("Range","Locked","Split"):
            c=reduce(d,self.R)
            if self.kind=="Split":
                # Smooth local sensitivity surrogate, never a hard guarantee.
                strength=h.flatten(1).clamp(0.,1.)
                block=c*(1.-strength)
            elif self.kind=="Locked":
                block=c+reduce(anchor,self.R)-u
            else:block=c
            d=d-expand(block,self.D)
        return anchor+d
def metrics(p,y):
    rel=(p-y).norm(dim=1)/y.norm(dim=1)
    return rel.mean().item(),(p-y).norm(dim=1).sum().div(y.norm(dim=1).sum()).item()
def objective(pred,t):
    err=(pred-t).flatten(1)
    d=t.square().sum(1).clamp_min(1e-8)
    return (err.square().sum(1)/d+1e-8).sqrt().log().mean()
def settings():
    torch.backends.cudnn.allow_tf32=True
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.benchmark=False
def opt(net,lr):
    return torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=1.e-4,betas=(.9,.99))
def step(net,op,d,ix):
    v,h,u,x,y=get_batches(d,ix)
    op.zero_grad(set_to_none=True)
    loss=objective(net(v,h,u,x),y)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(),.5)
    op.step()
    return loss
@torch.no_grad()
def predict(net,d):
    n=len(d[0])
    out=[]
    for ix in torch.arange(n,device="cuda").split(64):
        v,h,u,x,_=get_batches(d,ix)
        out.append(net(v,h,u,x).clamp(0,1))
    p=torch.cat(out)
    assert torch.isfinite(p).all()
    return p
def pool(data):
    return [torch.cat(part)for part in zip(*data)]

def pilot(root,home,i):
    settings()
    torch.manual_seed(3371)
    kind=KINDS[i]
    net=Net(kind).cuda()
    tr=pool([read(home,"train",m)for m in range(3)])
    dev=[read(home,"dev",m)for m in range(3)]
    op=opt(net,1.5e-3)
    gen=torch.Generator(device="cuda").manual_seed(3592)
    order=torch.randint(len(tr[0]),(1024,24),generator=gen,device="cuda")
    prefix=ar.sha(order.cpu().numpy().tobytes())
    par=sum(v.numel()for v in net.parameters())
    print("enter",kind,par,flush=True)
    el=0.
    rows=[]
    for j in range(8):
        if j==6:op.param_groups[0]["lr"]*=.25
        start=tick()
        for ix in order[j*128:j*128+128]:
            loss=step(net,op,tr,ix)
        el+=tick()-start
        for m,data in enumerate(dev):
            p=predict(net,data)
            val,rat=metrics(p,data[-1])
            rows.append(dict(kind=kind,params=par,m=m,step=(j+1)*128,seconds=el,mean=val,ratio=rat,order=prefix))
        print("dev",kind,(j+1)*128,round(el,2),*(round(v["mean"],5)for v in rows[-3:]),flush=True)
    ar.put(root/f"part{i}.json",dict(peak=torch.cuda.max_memory_allocated(),rows=rows))
    print("end",i,flush=True)
def summary(root,home):
    rows=[r for i in range(8)for r in ar.get(root/f"part{i}.json")["rows"]]
    assert len({r["order"] for r in rows})==1
    table(root/"curves.csv",rows)
    for k in KINDS:print(k,*[round(r["mean"],5)for r in rows if r["kind"]==k and r["step"]==1024])
    archive(home,root,["curves.csv"],"pack351_")

if __name__=="__main__":
    root,home,job=Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3]
    assert root.name==ROOT
    if job=="summary":summary(root,home)
    else:pilot(root,home,int(job))
