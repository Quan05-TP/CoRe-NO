"""Probe frozen H392 speed fields with unseen source laws and noise added only at inference."""
from pathlib import Path
import sys,numpy as np,torch,math
from . import warm391 as p,blind392 as b,sound363 as w,test373 as v,fresh390 as a
from .registry import ar,table,save
from .report69 import archive
from .mesh303 import tick
ROOT="shift409a"
LOCK="ade2188e665ae9b3a52b8044fc75046f9b66922b72aab1142dca3fcfe9c266c8"
METHODS=(*b.METHODS,"oracle")
DIST=("smooth","beads","rings")
NOISE=(0.,.1,.32)
N=128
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
        pred=next(v.prox(model,u,True,.001,(64,)))[1]
        err=pred.reshape(len(NOISE),len(X),-1)-X
        values=torch.stack([err.norm(dim=2)/den,err[:,:,8192:].norm(dim=2)/den,forward.expand(len(NOISE),-1)],-1)
        assert values.isfinite().all()
        data.append(values.cpu().numpy())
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
    assert z.shape==(8,len(METHODS),3,3*N,3)
    raw=[];rows=[]
    for j,name in enumerate(DIST):
        for k,sigma in enumerate(NOISE):
            for q,metric in enumerate(("image","far","forward")):
                if q==2 and k:continue
                x=z[:,:,k,j*N:j*N+N,q]
                for m,method in enumerate(METHODS):
                    for i in range(8):
                        raw.append(dict(source=name,noise=sigma,metric=metric,medium=i,method=method,mean=x[i,m].mean()))
                u=METHODS.index("twin")
                opts=[idx for idx,m in enumerate(METHODS)if m not in ("twin","oracle")]
                rng=np.random.default_rng(90044)
                S=rng.multinomial(N,np.ones(N)/N,size=5000)/N
                M=rng.multinomial(8,np.ones(8)/8,size=5000)/8
                draws=np.einsum("imq,aq,ai->am",x,S,M,optimize=True)
                mu=x.mean((0,2))
                for ctrl in ("timed","best"):
                    m=opts[np.argmin(mu[opts])]if ctrl=="best"else METHODS.index(ctrl)
                    d=(draws[:,opts].min(1)if ctrl=="best"else draws[:,m])-draws[:,u]
                    lo,hi=np.quantile(d,[.025,.975])
                    rows.append(dict(source=name,noise=sigma,metric=metric,control=ctrl,ref=METHODS[m],twin=mu[u],
                        mean=mu[m],oracle=mu[-1],drop=1.-mu[u]/mu[m],lo=lo,hi=hi,wins=int((x[:,u].mean(1)<x[:,m].mean(1)).sum())))
                    if ctrl=="best"and not k:print(name,metric,METHODS[m],round(mu[u],6),round(mu[m],6),round(lo,6),round(hi,6))
    table(root/"media.csv",raw)
    table(root/"paired.csv",rows)
    files=["paired.csv","media.csv"]
    ar.put(root/"sealed.json",dict(predictions=LOCK,hashes={k:ar.stamp(root/k)for k in files}))
    print("locked",ar.stamp(root/"sealed.json"))
    archive(home,root,[*files,"sealed.json"],"pack409_")
if __name__=="__main__":
    root,home,job=Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3]
    assert root.name==ROOT
    if job=="summary":summary(root,home)
    else:
        w.warm();wave=w.Wave()
        for i in (int(job),int(job)+4):run(root,home,i,wave)
        print("end",job,flush=True)
