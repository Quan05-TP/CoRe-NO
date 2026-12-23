"""Score fixed-budget rules on repeated initial data, resampling entire conditions."""
import json,sys
from pathlib import Path
import numpy as np
from ..h15.ranges import read,sha,write
from . import repeat_freeze as F
m=F.m
REPS=10000
METRICS=("contrast","single")


def forecast(s,measure,d,key,n):
    """measure(indices) returns only the requested n coordinates."""
    use=F.MAIN if key in F.AUX else key
    ix=d[use+"_plan"][:n]
    coef=d[f"{use}_{n}_map"]
    kind=F.center_name(key)
    if kind=="Direct":x=(s@d["X"][:,ix])[:,None];y=(s@d["Y"])[:,None]
    elif kind=="Diagonal":x=m.center(s,d["x"],kind)[:,:,ix];y=m.center(s,d["y"],kind)
    elif kind=="Persist":
        x=s[:,None,ix%m.N]
        y=np.tile(s,(1,m.LEADS))[:,None]
    elif kind=="Zero":x,y=0.,0.
    else:raise ValueError(kind)
    u=measure(ix)
    if u.shape!=(len(s),m.g.E.B,n):raise ValueError("observations")
    return (u-x)@coef+y


def spread(y):return y-y.mean(1,keepdims=True)


def risk(p,y,hold):
    residual=y-p
    broad=spread(y)
    diff=spread(residual)
    def energy(u):return np.mean(u*u,axis=(1,2))
    def band(u):return (u.reshape(len(y),len(y[0]),m.LEADS,m.N)**2).mean((1,3))
    def rel(a,b):return a/b.clip(min=1.e-22)
    def bandrel(a,b):return rel(band(a),band(b))
    d=dict(contrast=rel(energy(diff),energy(broad)),single=rel(energy(residual),energy(y-hold)),
           lead=bandrel(diff,broad),absolute=bandrel(residual,y-hold),rmse=energy(residual)**.5,
           center=energy(residual.mean(1,keepdims=True)))
    np.testing.assert_allclose(d["center"]+energy(diff),energy(residual),atol=1.e-15,rtol=1.e-9)
    return {k:v.tolist()for k,v in d.items()}


def contest(tab,metric,weights):
    keys=list(tab)
    if metric=="contrast":keys=[k for k in keys if k not in F.AUX]
    names=[k for k in keys if k!=F.MAIN]
    loss=np.array([tab[k][metric]for k in [F.MAIN,*names]])
    u=loss.mean(-1)
    if not np.isfinite(loss).all():raise ValueError(metric)
    r=weights@loss.T
    best=np.argmin(u[1:])
    def diff(i):
        if i is None:baseline=r[:,1:].min(1);point=u[best+1]
        else:baseline=r[:,i+1];point=u[i+1]
        d=100*(baseline-r[:,0])
        return dict(gain=float(100*(point-u[0])),ci=np.percentile(d,[2.5,97.5]).tolist())
    return dict(primary=float(100*(1.-u[0])),opponent=names[best],
            opponent_skill=float(100*(1.-u[best+1])),wins=int((loss[0]<loss[1:].min(0)).sum()),
            all=diff(None),comparisons={k:diff(j)for j,k in enumerate(names)})


def evaluate(k,r,bank,book,labels):
    s,x,_=m.b.rows(r,book,k,"blind")
    y=[]
    for a in book["records"][k]["blind"]:
        f=labels/k/f"{a['gid']:04d}.npz"
        if sha(f.read_bytes())!=a["target"]:raise ValueError("truth")
        y.append(read(f)["y"].reshape(m.g.E.B,m.b.Q))
    y=np.stack(y).astype("f8")
    if y.shape!=(10,256,m.b.Q):raise ValueError("groups")
    hold=np.tile(s,(1,m.LEADS))[:,None]
    v=spread(y)
    lower=(v**2).mean((1,2))
    test=lower/((hold-y)**2).mean((1,2)).clip(min=1.e-22)
    rules={}
    for key in F.roster():
        name=F.MAIN if key in F.AUX else key
        ids=bank[name+"_plan"]
        rules[key]=dict(actions=ids.tolist(),mix=float(bank[name+"_mix"]),
                    times=np.bincount(ids//m.N,minlength=m.STEPS).tolist())
    table={}
    for n in F.BUDGETS:
        race={}
        for key in F.roster():
            def purchase(ids):
                if len(set(ids))!=n or len(ids)!=n:raise ValueError("over budget")
                return x[:,:,ids]
            p=forecast(s,purchase,bank,key,n)
            record=risk(p,y,hold)
            if key in F.AUX:
                np.testing.assert_allclose(record["contrast"],race[F.MAIN]["contrast"],atol=1.e-9)
            race[key]=record
        table[str(n)]=race
    return dict(lower=lower.tolist(),unbiased=(lower*256/255).tolist(),share=test.tolist(),
                volume=int(len(y)*len(y[0])),rules=rules,table=table)


def summary(report):
    rng=np.random.default_rng(89613)
    stats={}
    for k in F.SYSTEMS:
        q=report["panels"][k]
        weights=rng.multinomial(10,np.full(10,.1),REPS)/10.
        stats[k]={n:{z:contest(q["table"][n],z,weights)for z in METRICS}
                  for n in map(str,F.BUDGETS)}
    return stats


def score(source,labels,folder,pin,target):
    locked=F.verify(folder,pin)
    doc=m.register(source)
    report=dict(lock=pin,design=m.PIN,panels={},draws=REPS)
    for k in F.SYSTEMS:
        bank=read(folder/(k+".npz"))
        report["panels"][k]=evaluate(k,source,bank,doc,labels)
    write(target/"records.json",report)
    write(target/"lock.json",locked)
    stats=summary(report)
    write(target/"races.json",stats)
    for k,d in stats.items():
        print(k,*[(a,d["75"][a]["primary"],d["75"][a]["opponent"],
              d["75"][a]["all"])for a in METRICS],flush=True)


def replay(folder,pin):
    from ..h15.publish import equal
    raw=(folder/"lock.json").read_bytes()
    if sha(raw)!=pin:raise ValueError("seal")
    d=json.loads(raw)
    if d["programs"]!=F.programs():raise ValueError("program")
    r=json.loads((folder/"records.json").read_bytes())
    if r["lock"]!=pin or r["design"]!=m.PIN or r["draws"]!=REPS:raise ValueError("record")
    for k in F.SYSTEMS:
        if r["panels"][k]["volume"]!=2560:raise ValueError("draws per condition")
        for key,a in r["panels"][k]["rules"].items():
            if sum(a["times"])!=75 or len(set(a["actions"]))!=75:raise ValueError("actions")
        for n in F.BUDGETS:
            if set(r["panels"][k]["table"][str(n)])!=set(F.roster()):raise ValueError("rules")
    equal(summary(r),json.loads((folder/"races.json").read_bytes()))
    print("Verified",len(F.SYSTEMS),len(F.roster()),F.BUDGETS,REPS)

if __name__=="__main__":
    if len(sys.argv)==3:replay(Path(sys.argv[1]),sys.argv[2])
    else:score(*map(Path,sys.argv[1:4]),sys.argv[4],Path(sys.argv[5]))
