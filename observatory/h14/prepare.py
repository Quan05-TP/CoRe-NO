"""Source design and deployment separated from hidden response scoring."""
from pathlib import Path
import time,sys,json
import numpy as np
from observatory.inputs import save,sha
from . import menu,laws,policy,trace,propagation
from observatory.h13 import regression,legacy,policy as old

TASKS=("Acoustic","RB")
TEST={"Acoustic":64,"RB":50}
TRAINING=dict(Acoustic=("RB",),RB=("Acoustic",))
ANALYTIC=("Joint","Probe","Shrink","Wave","Independent","Roll","Advect")
COMMON=(*ANALYTIC,"Hold","Average","Ridge","KRR","AKR","GP","Trace","Pilot","Propagate","Mixture","Retarded","Sweep","Drift","Standing")
PLANS=len(menu.PLANS)
N={"train":32,"val":16,"cal":16,"test":None}


def read(path):
    with np.load(path,allow_pickle=False) as f:
        return dict(f)


def load(root,t,part):
    p=root/"data"/f"{t}.{part}.npz"
    m=json.loads((root/"inventory.json").read_bytes())
    if sha(p)!=m[p.name]:
        raise ValueError("input checksum "+t+part)
    d=read(p)
    n=N[part] or TEST[t]
    if d["x"].shape!=(n,13,3,20,20) or len(set(d["group"]))!=n or len(d["block"])!=n:
        raise ValueError("sizes")
    if np.any(d["x"][:,:4,1:]):
        raise ValueError("invalid early channels")
    if (d["x"][:,:,:,5:15,5:15]!=0.).any():
        raise ValueError("interior not removed")
    if set(d)!={"x","group","block"}|({"y"} if part!="test" else set()):
        raise ValueError("contents")
    return d


def raw(root,t,part):
    slices=[load(root,u,part) for u in TRAINING[t]]
    return {k:np.concatenate([s[k] for s in slices]) for k in slices[0]}


def gp(z,k):
    # Unit-amplitude isotropic scalar GPs with seven distinct space/time settings.
    # A distinct intercept per field. Cross-channel inference is covered by Joint.
    q=menu.PLANS[k]
    take=q[:,1]==0
    u=q[take][:,[0,2,3]].astype(float)
    dst=laws.DEST[:,[0,2,3]]
    delta=u[:,None]-np.vstack([u,dst])
    out=[]
    for s,t,n in [(1.,1.,.01),(2.5,.8,.001),(2.5,4.,.001),(2.5,4.,.15),
                  (6.5,.8,.001),(6.5,4.,.001),(6.5,4.,.15)]:
        kernel=np.exp(-.5*np.sum((delta/[t,s,s])**2,2))
        cov=kernel[:,:len(u)]+np.eye(len(u))*n
        precision=laws.center_gram(cov[None],np.zeros(len(u),int))[0][0]
        out.append(z[:,take]@precision@(kernel[:,-16:]-kernel[:,-32:-16]))
    return np.stack(out)


def features(z,k):
    a,d=laws.posterior(z,k)
    p,f=propagation.predict(z,np.full(len(z),k))
    modes=np.einsum("nck,cm->nmk",p,laws.ROT)
    return np.concatenate([a,d,modes,np.broadcast_to(f[:,None],(len(z),16,20))],2).astype("f4")


def compile_source(batch):
    x=batch["x"]
    y=menu.movement(batch["y"])
    rows=[]
    for k,plan in enumerate(menu.PLANS):
        v=menu.select(x,plan)
        z,s=menu.normalize(v,np.repeat(k,len(x)))
        rows.append(dict(z=z.astype("f4"),feat=features(z,k),y=(y/s).astype("f4"),sd=s))
    return dict(first=menu.select(x,menu.FIRST),group=batch["group"],
                **{key:np.stack([r[key] for r in rows]) for key in rows[0]})


def loss(p,y):
    return np.mean(np.sqrt(np.mean((p-y)**2,-1))/(.03+np.sqrt(np.mean(y*y,-1))),-1)



def pilot(z):
    c=z-z.mean(1,keepdims=True)
    scale=policy.rms(c)[:,None].clip(1.e-8)
    p,f=propagation.predict(c/scale)
    return p[:,:,0]*scale,f

def make(root,t):
    if (root/"labels").exists() or (root/"seal.json").exists():
        raise ValueError("closed")
    used={u+"."+k+".npz" for u in TRAINING[t] for k in ("train","val","cal")}
    m=json.loads((root/"inventory.json").read_bytes())
    manifest=root/"manifests"/(t+".json")
    manifest.parent.mkdir(exist_ok=True)
    manifest.write_text(json.dumps({k:m[k] for k in used},sort_keys=True))
    s,v,h=[raw(root,t,k) for k in ("train","val","cal")]
    data={k:np.concatenate([a[k] for a in (s,v,h)]) for k in s}
    if len(set(data["group"]))!=sum(N[k] for k in ("train","val","cal")):
        raise ValueError("overlap")
    c=compile_source(data)
    c["cut"]=np.array(N["train"])
    save(root/"cache"/(t+".npz"),**c)
    print("source ready",t,len(data["group"]),flush=True)

def build(root,t,design,budget):
    if (root/"labels").exists() or (root/"seal.json").exists():
        raise ValueError("closed")
    cache=read(root/"cache"/(t+".npz"))
    s,v,h=[raw(root,t,k) for k in ("train","val","cal")]
    u=load(root,t,"test")
    if set(u["group"])&set(cache["group"]):
        raise ValueError("overlap")
    n=N["train"]
    end=n+N["val"]
    train={k:cache[k][:,:n] for k in ("feat","sd","y")}
    train["first"]=cache["first"][:n]
    rows=[]
    for item in (h,u):
        first=menu.select(item["x"],menu.FIRST)
        ids,utility=design.choose(first,laws.pilot_features(first)[1],policy.reference(first,train))
        z=[]
        for k in ids:
            a,b=menu.acquire(item["x"],lambda _:k)
            z.append(a)
        rows.append((ids,np.stack(z),utility,first))
    ids=np.concatenate([r[0] for r in rows],1).ravel()
    obs=np.concatenate([r[1] for r in rows],1).reshape(-1,75)
    z,sd=menu.normalize(obs,ids)
    q=dict(z=z.astype("f4"),sd=sd,ids=ids,utility=rows[1][2])
    q["feat"]=np.empty((len(ids),16,40),dtype="f4")
    controls={k:np.empty((len(ids),16)) for k in COMMON}
    for k in np.unique(ids):
        take=np.flatnonzero(ids==k)
        z=q["z"][take]
        tr,va=cache["z"][k,:n],cache["z"][k,n:end]
        a,b=cache["y"][k,:n],cache["y"][k,n:end]
        feat=features(z,k)
        q["feat"][take]=feat
        for j,name in enumerate(ANALYTIC):
            controls[name][take]=feat[:,:,j]@laws.ROT.T
        for j,name in enumerate(COMMON[-6:]):
            controls[name][take]=feat[:,:,14+j]@laws.ROT.T
        controls["Pilot"][take]=pilot(obs[take,:50])[0]/sd[take]
        controls["Hold"][take]=0.
        controls["Average"][take]=old.aggregate(feat)
        controls["Trace"][take]=trace.predict(z,k)
        for name,pred in regression.fit_predict(tr,a,va,b,z).items():
            controls[name][take]=pred
        chosen=loss(gp(va,k),b).argmin()
        controls["GP"][take]=gp(z,k)[chosen]
    for name,w in controls.items():
        q[name]=w*sd
    q.update(group=u["group"],block=u["block"],cal_y=menu.movement(h["y"]),cal_n=np.array(len(h["x"])))
    sites=np.vstack([menu.PILOT,menu.EXTRA[0]])
    sites=sites[np.lexsort(sites[:,::-1].T)]
    leg=legacy.run(s["x"][:,4:],s["y"],v["x"][:,4:],v["y"],u["x"][:,4:],sites)
    q.update({"old_"+k:a for k,a in leg.items()})
    if any(not np.isfinite(a).all() for a in q.values() if a.dtype.kind=="f"):
        raise ValueError("nonfinite forecasts")
    save(root/"query"/(t+"."+budget+".npz"),**q)
    print("query ready",t,len(u["group"]),flush=True)


if __name__=="__main__":
    make(Path(sys.argv[1]),sys.argv[2])
