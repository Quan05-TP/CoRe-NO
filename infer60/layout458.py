"""Fixed 8 + 8 aperture study. Training and development data only."""
from pathlib import Path
import sys,math,torch,numpy as np
from torch.nn import functional as F
from . import geo434 as g,iter436 as it
from .registry import ar,save,table
from .report69 import archive
from .mesh303 import tick
ROOT="layout458a"
N=2520
V=171
K=16
P=tuple(range(0,32,4))
def layouts():
    q=(1,3,6,10,15,18,23,27)
    add=[tuple(range(2,32,4)),q,tuple(-i%32 for i in q),(1,2,3,5,6,7,9,10)]
    for base,count in (((-6,-5,-3,-2,-1,1,2,5),8),((1,2,3,5,22,23,25,26),4)):
        add.extend(tuple((i+4*m)%32 for i in base)for m in range(count))
    plans=tuple(tuple(sorted(P+a))for a in add)
    assert len(set(plans))==len(plans)==K
    assert all(len(set(h))==16 and set(P)<=set(h)<set(range(32))for h in plans)
    return plans
class Map(it.Map):
    def __init__(self,home):
        super().__init__(home,6)
        self.all=self.pack
        self.weight=self.w
    def take(self,ids):
        # Slice before any temporal filtering. The full-array step stays fixed across all subsets.
        self.pack=tuple(a[list(ids)].contiguous()for a in self.all)
        self.w=self.weight[list(ids)].contiguous()
        self.ids=ids
        return self
    def estimate(self,y):
        assert y.shape[1:]==(len(self.ids),1800)
        return torch.cat([next(self.solve(q,(256,),.0003))[1]for q in y.split(36)])
def images(x):return x.reshape(-1,128,128)
def regions(x):
    return torch.stack([x.flatten(1).square().sum(1),images(x)[:,32:96,32:96].flatten(1).square().sum(1)],-1).sqrt()
def relative(x,y):return regions(x-y)/regions(y).clamp_min(.0001)
def pilots(m,y):
    m.take(P)
    z=m.estimate(y)
    aux=[]
    for wave,x in zip(y.split(32),z.split(32)):
        a=m.rhs(wave)
        b=m.rhs(wave-m.forward(x))
        energy=b.square().sum(1)
        diff=b.sum(1)
        aux.append(torch.stack([x,a.sum(1),a.std(1),diff,energy.sqrt(),(diff.square()-energy).clamp_min(0.).sqrt()],1))
    return torch.cat(aux).view(-1,6,128,128)
def patches(x):
    # 256 nonoverlapping 8x8 blocks
    return x.reshape(len(x),-1,16,8,16,8).transpose(3,4).reshape(len(x),-1,256,64)
def atoms(device):
    # Orthonormal spanning set for oriented local contrasts.
    u=torch.arange(8,device=device,dtype=torch.float64)-3.5
    x,y=torch.meshgrid(u,u,indexing="ij")
    theta=torch.arange(8,device=device,dtype=x.dtype)*math.pi/8
    axis=x.flatten()[:,None]*theta.cos()+y.flatten()[:,None]*theta.sin()
    a=torch.cat([torch.ones_like(axis[:,:1]),(1.7*axis).tanh(),torch.cos(1.6*axis)],1)
    return torch.linalg.qr(a)[0].float()
def dictionary(m,ids,dev):
    # Local Gram response, truncation sensitivity and cross-block response.
    # Evaluation never receives a test image or its residual.
    m.take(ids)
    u=atoms(dev)
    n=u.shape[1]
    one=torch.eye(256,device=dev)
    atom=(one[:,None,:,None]*u.T[None,:,None,:]).reshape(256*n,16,16,8,8).transpose(2,3).reshape(-1,16384)
    z=torch.cat([m.forward(block)for block in atom.split(64)])
    z=(torch.fft.irfft(torch.fft.rfft(z)*m.w.sqrt(),n=1800)).flatten(1)*m.step.sqrt()
    gram=(z@z.T).view(256,n,256,n)
    i=torch.arange(256,device=dev)
    G=gram[i,:,i,:]
    eye=torch.eye(n,device=dev)
    levels=G.diagonal(dim1=-2,dim2=-1).mean(-1)
    gram[i,:,i,:]=0.
    out=[levels]
    for rho in (.002,.02,.2):
        r=torch.linalg.inv(G+rho*eye)
        b=r*rho
        leak=(r@gram.flatten(2)).square().sum(1).view(256,256,n).sum(-1)/n
        out.extend([b.square().sum((1,2))/n,b.diagonal(dim1=1,dim2=2).mean(1),leak.sum(-1)])
    return torch.stack(out,-1),leak
def run(root,home,i):
    torch.backends.cuda.matmul.allow_tf32=False
    t=tick()
    x,y=g.load(home)
    a,b=g.load(home,"val")
    x=torch.cat([x,a]).flatten(1); y=torch.cat([y,b])
    assert len(x)==N+V
    model=Map(home)
    slot=torch.arange(i,len(x),8,device=x.device)
    pilot=pilots(model,y[slot][:,list(P)].contiguous())
    print("pilot",i,len(slot),float(relative(pilot[:,0].flatten(1),x[slot]).mean()),round(tick()-t,2),flush=True)
    rows=[];basis=[];cost=[];err=[];spread=[]
    for k in (i,i+8):
        ids=layouts()[k]
        m,z=dictionary(model,ids,x.device)
        basis.append(m);spread.append(z)
        result=model.take(ids).estimate(y[:,list(ids)])
        e=relative(result,x)
        assert torch.isfinite(e).all()
        err.append(patches(result-x).square().mean(-1).squeeze(1))
        cost.append(e)
        u,v=e[N:].mean(0).tolist()
        rows.append(dict(slot=i,k=k,whole=u,center=v,seconds=tick()-t))
        print("action",k,u,v,round(tick()-t,2),flush=True)
    sha=save(root/f"part{i}.npz",pilot=pilot.cpu().numpy(),basis=torch.stack(basis).cpu().numpy(),
        spread=torch.stack(spread).cpu().numpy(),errors=torch.stack(err).cpu().numpy(),loss=torch.stack(cost).cpu().numpy())
    ar.put(root/f"r{i}.json",dict(sha=sha,rows=rows,seconds=tick()-t))
    print("end",i,round(tick()-t,2),flush=True)
def summary(root,home):
    rec=[ar.get(root/f"r{i}.json")for i in range(8)]
    for i,q in enumerate(rec):assert ar.stamp(root/f"part{i}.npz")==q["sha"]
    rows=sorted([u for q in rec for u in q["rows"]],key=lambda q:q["k"])
    assert [q["k"]for q in rows]==list(range(K))
    table(root/"development.csv",rows)
    ar.put(root/"sealed.json",dict(records=rec,operator=ar.stamp(home/it.a.ROOT/"sealed.json"),pilot=list(P),layouts=layouts()))
    print("locked",ar.stamp(root/"sealed.json"))
    archive(home,root,["development.csv","sealed.json"],"pack458_")
if __name__=="__main__":
    root,home,job=Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3]
    assert root.name==ROOT
    if job=="summary":summary(root,home)
    else:run(root,home,int(job))
