"""Source design and deployment separated from hidden response scoring."""
from pathlib import Path
import time,sys,json
import numpy as np
from observatory.inputs import save,sha
from . import menu,laws,policy,regression,legacy,trace

TASKS=("Acoustic","RB","Radiative")
TRAINING=dict(Acoustic=("RB",),RB=("Acoustic",),Radiative=("Acoustic","RB"))
ANALYTIC=("Joint","Probe","Shrink","Wave","Independent","Roll","Advect")
COMMON=(*ANALYTIC,"Hold","Average","Ridge","KRR","AKR","GP","Trace")
PLANS=len(menu.PLANS)
N={"train":32,"val":16,"cal":16,"test":64}


def read(path):
    with np.load(path,allow_pickle=False) as f:
        return dict(f)


def load(root,t,part):
    p=root/"data"/f"{t}.{part}.npz"
    m=json.loads((root/"inventory.json").read_bytes())
    if sha(p)!=m[p.name]:
        raise ValueError("input checksum "+t+part)
    d=read(p)
    n=N[part]
    if d["x"].shape!=(n,9,3,20,20) or len(set(d["group"]))!=n or len(d["block"])!=n:
        raise ValueError("sizes")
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
    return np.concatenate([a,d],2).astype("f4")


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


def make(root,t):
    if (root/"labels").exists():
        raise ValueError("labels not permitted")
    started=time.monotonic()
    used={u+"."+k+".npz" for u in TRAINING[t] for k in ("train","val","cal")}
    used.add(t+".test.npz")
    m=json.loads((root/"inventory.json").read_bytes())
    manifest=root/"manifests"/(t+".json")
    manifest.parent.mkdir(exist_ok=True)
    manifest.write_text(json.dumps({k:m[k] for k in used},sort_keys=True))
    s,v,h=[raw(root,t,k) for k in ("train","val","cal")]
    u=load(root,t,"test")
    group=np.concatenate([a["group"] for a in (s,v,h,u)])
    if len(set(group))!=len(group):
        raise ValueError("overlap")
    cache=compile_source(dict(x=np.concatenate([s["x"],v["x"]]),y=np.concatenate([s["y"],v["y"]]),
                              group=np.concatenate([s["group"],v["group"]])))
    n=len(s["x"])
    train={k:(a[:n] if k in ("first","group") else a[:,:n]) for k,a in cache.items()}
    decision=policy.fit(train)
    valid=decision.decide(cache["first"][n:],"Active")
    cache.update(val=valid,cut=np.array(n))
    save(root/"cache"/(t+".npz"),**cache)
    print("cache",t,time.monotonic()-started,flush=True)
    rows=[]
    x=np.concatenate([h["x"],u["x"]])
    m=len(h["x"])
    for name in menu.POLICIES:
        # Random is reproduced per split, independent of split size.
        a,b=[menu.acquire(w["x"],lambda p:decision.decide(p,name)) for w in (h,u)]
        ids=np.r_[a[1],b[1]]
        z,sd=menu.normalize(np.concatenate([a[0],b[0]]),ids)
        rows.append(dict(z=z.astype("f4"),sd=sd,ids=ids))
    q={k:np.concatenate([r[k] for r in rows]) for k in rows[0]}
    total=len(q["ids"])
    q["feat"]=np.empty((total,16,14),dtype="f4")
    controls={k:np.empty((total,16)) for k in COMMON}
    for k in np.unique(q["ids"]):
        take=np.flatnonzero(q["ids"]==k)
        z=q["z"][take]
        tr,va=cache["z"][k,:n],cache["z"][k,n:]
        a,b=cache["y"][k,:n],cache["y"][k,n:]
        feat=features(z,k)
        q["feat"][take]=feat
        for j,name in enumerate(ANALYTIC):
            controls[name][take]=feat[:,:,j]@laws.ROT.T
        controls["Hold"][take]=0.
        controls["Average"][take]=policy.aggregate(feat)
        controls["Trace"][take]=trace.predict(z,k)
        for name,pred in regression.fit_predict(tr,a,va,b,z).items():
            controls[name][take]=pred
        chosen=loss(gp(va,k),b).argmin()
        controls["GP"][take]=gp(z,k)[chosen]
    for name,w in controls.items():
        q[name]=w*q["sd"]
    q.update(group=u["group"],block=u["block"],cal_y=menu.movement(h["y"]),cal_n=np.array(m))
    # Same number of measurements, fixed scalar inputs. Kept in a separate table.
    sites=np.vstack([menu.PILOT,menu.EXTRA[0]])
    sites=sites[np.lexsort(sites[:,::-1].T)]
    old=legacy.run(s["x"],s["y"],v["x"],v["y"],u["x"],sites)
    q.update({"old_"+k:a for k,a in old.items()})
    if any(not np.isfinite(a).all() for a in q.values() if a.dtype.kind=="f"):
        raise ValueError("nonfinite forecasts")
    save(root/"query"/(t+".npz"),**q)
    print("query",t,len(x),time.monotonic()-started,flush=True)


if __name__=="__main__":
    make(Path(sys.argv[1]),sys.argv[2])
