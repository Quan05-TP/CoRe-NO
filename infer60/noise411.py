"""Exploratory discrepancy stopping. Reuse H409 records. No noise labels in the rule."""
from pathlib import Path
import sys,numpy as np,torch,math
from . import warm391 as p,blind392 as b,sound363 as w,test373 as v,fresh390 as a
from .registry import ar,table,save
from .report69 import archive
from .mesh303 import tick
ROOT="noise411a"
LOCK="ade2188e665ae9b3a52b8044fc75046f9b66922b72aab1142dca3fcfe9c266c8"
METHODS=(*b.METHODS,"oracle")
DIST=("smooth","beads","rings")
NOISE=(0.,.1,.32)
N=128
STEPS=(1,2,4,8,16,32,64)
RULES=("fixed","stop","protected","gridFloor")
def sources():
    r=torch.arange(128,device="cuda")-63.5
    u,v0=torch.meshgrid(r,r,indexing="ij")
    rng=a.generator(780035)
    def draw():return torch.rand((N,1,1),generator=rng,device="cuda")
    out=[]
    for k in DIST:
        z=torch.zeros(N,128,128,device="cuda")
        for _ in range(4 if k!="beads"else 14):
            x=u-94.*(draw()-.5);y=v0-94.*(draw()-.5)
            d=x.square()+y.square()
            if k=="rings":h=torch.exp(-.5*((d.sqrt()-6.-13.*draw())/(.5+draw()))**2)
            else:
                width=(5.+9.*draw())if k=="smooth"else(.7+draw())
                h=torch.exp(-d/(2*width.square()))
            z=torch.maximum(z,h*(.35+.65*draw()))
        out.append(z.flatten(1))
    return torch.cat(out)
def run(root,home,i,wave):
    t=tick()
    src=home/p.SOURCE/"sealed.json"
    assert ar.stamp(src)==p.LOCK
    f=src.parent/f"truth{i}.npz"
    assert ar.stamp(f)==ar.get(src)["records"][i]["files"]["truth"]
    with np.load(f,allow_pickle=False)as d:truth=torch.from_numpy(d["c"]).cuda()
    rec=home/b.ROOT/"sealed.json"
    assert ar.stamp(rec)==LOCK
    f=rec.parent/f"prediction{i}.npz"
    assert ar.stamp(f)==ar.get(rec)["predictions"][i]
    with np.load(f,allow_pickle=False)as d:speeds={k:torch.from_numpy(d[k+"_speed"]).cuda()for k in b.METHODS}
    X=sources()
    x=v.reduce(X,v.resize(dtype=torch.float32))
    B=v.operator(wave,truth)
    y=x@B.float()
    noise=torch.randn(y.shape,device="cuda",generator=a.generator(44225+i))
    noise=noise*(y.norm(dim=1)/noise.norm(dim=1))[:,None]
    obs=torch.cat([y+scale*noise for scale in NOISE])
    den=X.norm(dim=1)
    rows=[];data=[]
    for method in METHODS:
        op=B if method=="oracle"else v.operator(wave,speeds[method])
        forward=(x@op.float()-y).norm(dim=1)/y.norm(dim=1)
        l,Q=v.spec(op@op.T)
        model=v.View((op,Q,l),.01)
        u=model.measure(obs)
        # For row map B, the right singular directions V = B.T @ Q @ diag(l**-0.5).
        # Work in a stable retained subspace. The orthogonal complement contains
        # measurement noise plus modeling error, even for zero noise.
        valid=l>l[-1]*1.e-7
        active=l[valid].sqrt()
        V=Q[:,valid]
        obs2=obs.double()
        measure=((obs2@op.T)@V)/active
        floor=(obs2.square().sum(1)-measure.square().sum(1)).clamp_min(0)
        predicted=floor*(len(active)/(obs.shape[1]-len(active)))
        errors=[];residual=[]
        for num,pred in v.prox(model,u,True,.001,STEPS):
            err=pred.reshape(len(NOISE),len(X),-1)-X
            errors.append(torch.stack((err.norm(dim=2)/den,err[:,:,8192:].norm(dim=2)/den),2))
            yhat=(model.latent(pred).double()@V)*active
            residual.append((yhat-measure).square().sum(1))
        res=torch.stack(residual,-1)
        # Predict the first point below the per-record noise floor.
        idx=(res>predicted[:,None]*1.05)
        stop=idx.long().cumprod(1).sum(1).clamp_max(len(STEPS)-1)
        # Keep the long solve when the estimated noise is small.
        ratio=(floor/obs2.square().sum(1)).sqrt()
        fixed=torch.full_like(stop,len(STEPS)-1)
        protected=torch.where(ratio>.07,stop,fixed)
        err=torch.stack(errors,2).reshape(-1,len(STEPS),2)
        best=err[:,:,0].argmin(1)
        select=torch.stack((fixed,stop,protected,best),1)
        blocks=err.gather(1,select[:,:,None].expand(-1,-1,2))
        count=torch.tensor(STEPS,device=obs.device)[select]
        data.append(torch.cat((blocks,count[:,:,None],ratio[:,None,None].expand(-1,len(RULES),1)),2).reshape(
                    len(NOISE),len(DIST),N,len(RULES),4).cpu().numpy())
        print("predict",i,method,round(tick()-t,1),flush=True)
    r=save(root/f"loss{i}.npz",loss=np.stack(data))
    ar.put(root/f"r{i}.json",dict(sha=r))
    print("case",i,tick()-t,flush=True)
def summary(root,home):
    out=[]
    for i in range(8):
        f=root/f"loss{i}.npz"
        assert ar.get(root/f"r{i}.json")["sha"]==ar.stamp(f)
        with np.load(f,allow_pickle=False)as g:out.append(g["loss"])
    z=np.stack(out).astype(float)
    assert z.shape==(8,len(METHODS),3,3,N,len(RULES),4)and np.isfinite(z).all()
    rows=[];pairs=[]
    for j,name in enumerate(DIST):
        for k,sigma in enumerate(NOISE):
            arr=z[:,:,k,j]
            mu=arr.mean((0,2))
            for m,method in enumerate(METHODS):
                for h,rule in enumerate(RULES):
                    a0,a1,count,rho=mu[m,h]
                    rows.append(dict(source=name,noise=sigma,method=method,rule=rule,image=a0,far=a1,count=count,rho=rho))
            u=METHODS.index("twin")
            opts=[i for i,n in enumerate(METHODS)if n not in ("twin","oracle")]
            rng=np.random.default_rng(90044)
            S=rng.multinomial(N,np.ones(N)/N,size=5000)/N
            M=rng.multinomial(8,np.ones(8)/8,size=5000)/8
            draws=np.einsum("imqr,aq,ai->amr",arr[:,:,:,:,0],S,M,optimize=True)
            for h,rule in enumerate(RULES):
                m=opts[np.argmin(mu[opts,h,0])]
                d=draws[:,opts,h].min(1)-draws[:,u,h]
                lo,hi=np.quantile(d,[.025,.975])
                pairs.append(dict(source=name,noise=sigma,rule=rule,control=METHODS[m],twin=mu[u,h,0],
                    mean=mu[m,h,0],drop=1-mu[u,h,0]/mu[m,h,0],lo=lo,hi=hi,
                    wins=int((arr[:,u,:,h,0].mean(1)<arr[:,m,:,h,0].mean(1)).sum())))
            print(name,sigma,np.round(mu[u,:,0],5),np.round(mu[-1,:,0],5))
    table(root/"means.csv",rows)
    table(root/"paired.csv",pairs)
    files=["paired.csv","means.csv"]
    ar.put(root/"sealed.json",dict(predictions=LOCK,hashes={k:ar.stamp(root/k)for k in files}))
    print("locked",ar.stamp(root/"sealed.json"))
    archive(home,root,[*files,"sealed.json"],"pack411_")
if __name__=="__main__":
    root,home,job=Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3]
    assert root.name==ROOT
    if job=="summary":summary(root,home)
    else:
        w.warm();wave=w.Wave()
        for i in (int(job),int(job)+4):run(root,home,i,wave)
        print("end",job,flush=True)
