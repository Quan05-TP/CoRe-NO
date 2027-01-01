"""Freeze all 8+8 decisions using the 8-channel history file before evaluating actions."""
from pathlib import Path
import sys,torch,numpy as np
from . import layout458 as d,choose459 as f,visible445 as x
from .registry import ar,save,table
from .report69 import archive
from .mesh303 import tick
ROOT="select460a"
CHEAP=("validation","uniform","geometry","energy","empirical_map","bias","interference")
def stage(root,home):
    # Evaluator. Only the eight pilots go into this artifact.
    src=home/x.ROOT
    with np.load(src/"measure.npz",allow_pickle=False)as z:
        assert ar.stamp(src/"measure.npz")==ar.get(src/"input.json")["sha"]
        wave=z["history"][:,list(d.P),:].copy()
    assert wave.shape==(x.N,8,1800)
    sha=save(root/"pilot.npz",wave=wave)
    ar.put(root/"source.json",dict(sha=sha,original=ar.stamp(src/"input.json"),pilot=list(d.P)))
def fixed(pilot,raw):
    b=raw["basis"]
    one=d.regions(pilot.device)
    weight=d.patches(pilot[:,0]).square().mean(-1)[:,0]
    w=weight+.05*weight.mean(1,keepdim=True)
    m=w[:,None,:]*one[None]
    m=m/m.sum(-1,keepdim=True).clamp_min(1.e-10)
    z=one/one.sum(-1,keepdim=True)
    val=raw["loss"][:,d.N:].mean(1).argmin(0)
    geom=(z@b[...,5].T).argmin(-1)
    energy=-(m@b[...,0].T)
    bias=m@b[...,4].T
    maps=m@raw["errors"][:,:d.N].mean(1).T
    # At rho .2 combine cross-patch coupling with squared bias.
    leak=torch.einsum("brp,kpq,bq->brk",m,raw["spread"],w/w.sum(-1,keepdim=True).clamp_min(1.e-9))
    score=m@b[...,7].T+leak
    return (val.expand(len(pilot),2),torch.zeros_like(m[...,0],dtype=torch.long),geom.expand(len(pilot),2),
       energy.argmin(-1),maps.argmin(-1),bias.argmin(-1),score.argmin(-1))
def run(root,home):
    t=tick()
    f.setup()
    src=home/f.ROOT/"sealed.json"
    doc=ar.get(src)
    assert ar.stamp(home/d.ROOT/"sealed.json")==doc["source"]
    assert ar.stamp(root/"pilot.npz")==ar.get(root/"source.json")["sha"]
    with np.load(root/"pilot.npz",allow_pickle=False)as z:wave=torch.from_numpy(z["wave"]).cuda()
    assert wave.shape==(x.N,8,1800)
    torch.backends.cuda.matmul.allow_tf32=False
    model=d.Map(home)
    t0=tick()
    pilot=d.pilots(model,wave)
    t1=tick()
    f.setup()
    u,raw=f.read(home)
    stat=f.features(raw);y,z=f.patchloss(raw)
    rows=[]
    decisions=[]
    def record(method,budget,seed,idx,cost,source):
        a=idx.cpu().numpy()
        assert a.shape==(x.N,2)and a.min()>=0 and a.max()<d.K
        decisions.append(a)
        rows.append(dict(method=method,budget=budget,seed=seed,seconds=cost,source=source,
             whole=len(np.unique(a[:,0])),center=len(np.unique(a[:,1])),sha=ar.sha(a.tobytes())))
    for r in doc["records"]:
        k,s,b=r["method"],r["seed"],r["budget"]
        path=src.parent/(f.name(k,s,b)+".npz")
        assert ar.stamp(path)==r["sha"]
        m=f.build(k,s,u,stat,y,z)
        with np.load(path,allow_pickle=False)as j:m.load_state_dict({key:torch.from_numpy(j[key])for key in j.files})
        start=tick()
        idx=f.predict(m,pilot).argmin(-1)
        record(k,b,s,idx,tick()-start,r["sha"])
    start=tick()
    selected=fixed(pilot,raw)
    elapsed=tick()-start
    assert len(selected)==len(CHEAP)
    for k,idx in zip(CHEAP,selected):record(k,"fixed",0,idx,elapsed,doc["source"])
    assert len(rows)==24+len(CHEAP)
    sha=save(root/"private.npz",actions=np.stack(decisions),pilot=pilot[:,0].cpu().numpy())
    table(root/"decisions.csv",rows)
    ar.put(root/"sealed.json",dict(training=ar.stamp(src),source=ar.get(root/"source.json"),private=sha,rows=rows,
        pilot=t1-t0,setup=t0-t,seconds=tick()-t))
    print("locked",ar.stamp(root/"sealed.json"))
    archive(home,root,["sealed.json","decisions.csv"],"pack460_")
if __name__=="__main__":
    home=Path(sys.argv[1]);root=home/ROOT;root.mkdir(exist_ok=True)
    if sys.argv[2]=="stage":stage(root,home)
    else:run(root,home)
