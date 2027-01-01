"""Training-only linear wave identification and inverse baselines on validation."""
from pathlib import Path
import sys,time,math
import numpy as np
import torch
from .registry import ar,table,save
from .report69 import archive
from .wave347 import SPLIT
STAMP="53a66e1731b75f8dc4d5e32758e718d2487ff4a81d11be591877c224728d8af2"
STAGE="linear348a"
LAM=(0.,1.e-14,1.e-12,1.e-10,1.e-8,1.e-6,1.e-4,1.e-2)
def load(home,m,s,k,allow_score=False):
    assert s in ("train","dev","test","digit") and k in ("x","y")
    assert k=="x"or s in ("train","dev")or allow_score
    path=home/SPLIT/"split.json"
    assert ar.stamp(path)==STAMP
    lock=ar.get(path)
    f=m+3*(s=="digit")
    a=lock["inputs"][f"{k}{f}_{s}"]
    assert a["medium"]==m
    src=path.parent/(a["name"]+".npz")
    assert ar.stamp(src)==a["sha"]
    with np.load(src,allow_pickle=False)as z:v=z["data"]
    if s in ("train","dev"):
        b=path.parent/"masks.npz"
        assert ar.stamp(b)==lock["mask"]
        with np.load(b,allow_pickle=False)as g:
            keep=g[f"m{m}_{s}"]
            if not keep.all():v=v[keep]
    assert v.shape[1:]==(128,128)
    return torch.from_numpy(v).to("cuda").reshape(len(v),-1)

def resize(kind="jax",dtype=torch.float64):
    j=torch.arange(64,device="cuda",dtype=dtype)[:,None]
    i=torch.arange(128,device="cuda",dtype=dtype)[None,:]
    z=(i-2*j-.5).abs()
    if kind=="mean":return (z<=.5).to(dtype)*.5
    if kind=="jax":z=z/2
    a=-.75 if kind=="torch"else -.5
    t=torch.where(z<=1,((a+2)*z-a-3)*z*z+1,torch.where(z<2,((a*z-5*a)*z+8*a)*z-4*a,0.))
    return t/t.sum(1,keepdim=True)

def reduce(target,R):return (R@target.reshape(-1,128,128)@R.T).flatten(1)
def expand(source,D):return (D@source.reshape(-1,64,64)@D.T).flatten(1)
def right(R):return torch.linalg.solve(R@R.T,R).T
def error(pred,y):
    d=(pred-y).norm(dim=1)
    t=y.norm(dim=1)
    assert t.min()>0 and d.isfinite().all()
    return dict(mean=(d/t).mean().item(),ratio=(d.sum()/t.sum()).item())

def spec(G):
    l,Q=torch.linalg.eigh(.5*(G+G.T))
    assert l[-1]>0 and torch.isfinite(l).all()
    return l.clamp(min=0),Q
def filt(l,r):
    return (l+l[-1]*r).clamp_min(l[-1]*1e-15).reciprocal()*(l>1e-15*l[-1])
def factors(X,Y,r=1e-13):
    l,Q=spec(X.T@X)
    solve=(Q*filt(l,r))@Q.T
    return l,solve@(X.T@Y),solve
def warm():
    torch.backends.cuda.matmul.allow_tf32=False
    torch.set_num_threads(1)
    spec(torch.eye(96,device="cuda",dtype=torch.float64))
    return time.perf_counter()

def direct(home,m):
    x,y,a,b=[load(home,m,s,k).double()for s in ("train","dev")for k in "xy"]
    tic=time.perf_counter()
    l,Q=spec(x@x.T)
    H=a@x.T@Q
    vals=[]
    for r in LAM:
        p=((H*filt(l,r))@Q.T)@y
        for name,v in (("direct",p),("direct_clip",p.clamp(0,1))):
            vals.append(dict(m=m,method=name,r=r,**error(v,b)))
    print("direct",m,min(vals,key=lambda x:x["mean"]),time.perf_counter()-tic,flush=True)
    return dict(metrics=vals,seconds=time.perf_counter()-tic)

def summary_spec(l):
    return {f"rank_{k}":int((l>l[-1]*10.**(-k)).sum()) for k in (4,6,8,10,12,14)}

def forward(root,home,m):
    x,y,a,b=[load(home,m,s,k).double()for s in ("train","dev")for k in "xy"]
    R=resize()
    D=right(R)
    u,v=reduce(y,R),reduce(b,R)
    tic=time.perf_counter()
    l,B,W=factors(u,x)
    decode=W@(u.T@y)
    q,Q=spec(B@B.T)
    print("forward",m,"relative",error(v@B,a),"ranks",summary_spec(q),flush=True)
    rows=[dict(m=m,method="forward",r=1e-13,**error(v@B,a)),
          dict(m=m,method="resize_oracle",r=0.,**error(expand(v,D),b)),
          dict(m=m,method="decode_oracle",r=1e-13,**error(v@decode,b))]
    # The two oracles take actual validation sources, audit only.
    H=a@B.T@Q
    for r in LAM:
        p=(H*filt(q,r))@Q.T
        t=expand(p,D)
        for name,z,truth in (("latent",p,v),("adjoint",t,b),("clipped",t.clamp(0,1),b),
                           ("linear_decode",p@decode,b),("decode_clip",(p@decode).clamp(0,1),b)):
            rows.append(dict(m=m,method=name,r=r,**error(z,truth)))
    print("inverse",m,min([q for q in rows if q["method"]=="clipped"],key=lambda x:x["mean"]),flush=True)
    torch.cuda.synchronize()
    secs=time.perf_counter()-tic
    # Full precision factors and regularized operators stay on the cluster.
    files={}
    for k,z in (("B",B),("Q",Q),("ev",q),("decode",decode)):
        files[k]=save(root/f"{k}{m}.npz",data=z.cpu().numpy())
    return dict(metrics=rows,seconds=secs,files=files,latent=summary_spec(l),forward=summary_spec(q))

def check(home,i):
    m=0
    x,y,a,b=[load(home,m,s,k).double()for s in ("train","dev")for k in "xy"]
    R=resize(("mean","torch")[i-6])
    tic=time.perf_counter()
    l,B,_=factors(reduce(y,R),x)
    rows=[dict(m=m,method=("box_forward","unfiltered_forward")[i-6],r=1e-13,**error(reduce(b,R)@B,a))]
    return dict(metrics=rows,seconds=time.perf_counter()-tic,latent=summary_spec(l))

def summary(root,home):
    docs=[ar.get(root/f"slot{i}.json")for i in range(8)]
    rows=[r for d in docs for r in d.pop("metrics")]
    assert len(rows)==3*(len(LAM)*7+3)+2
    table(root/"linear.csv",rows)
    best=[min((r for r in rows if (r["m"],r["method"])==k),key=lambda r:r["mean"]) for k in sorted({(v["m"],v["method"])for v in rows})]
    table(root/"best.csv",best)
    ar.put(root/"factors.json",dict(split=STAMP,slots=docs,results=ar.stamp(root/"linear.csv")))
    print("locked",ar.stamp(root/"factors.json"))
    print((root/"best.csv").read_text(),flush=True)
    archive(home,root,["linear.csv","best.csv","factors.json"],"pack348_")

if __name__=="__main__":
    root,home,task=Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3]
    assert root.name==STAGE
    if task=="summary":summary(root,home)
    else:
        tic=warm()
        i=int(task)
        assert 0<=i<8
        q=forward(root,home,i)if i<3 else direct(home,i-3)if i<6 else check(home,i)
        q["peak"]=torch.cuda.max_memory_allocated()
        ar.put(root/f"slot{i}.json",q)
        print("end",i,time.perf_counter()-tic,flush=True)
