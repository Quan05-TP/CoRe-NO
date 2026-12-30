"""Immutable pilot decisions, actual paid readings and predictions for H74."""
from pathlib import Path
import sys,time
import numpy as np,torch
from reach53.budget import configure,clock
from . import store74 as db,compare74 as c,layout74 as l
from .registry import ar,save,table,TICKS,SLOTS,checked

ROOT="test74"
STAGES=("buy","read")


def folder(home,group,phase):
    assert group in db.NAMES and phase in (*STAGES,"reference","score")
    return home/ROOT/group/phase


def seal(home,group,phase,key):
    assert phase in STAGES
    d=checked(folder(home,group,phase)/"seal.json",key)
    assert (d["group"],d["phase"])==(group,phase)
    assert d["readers"]==list(c.READERS)and d["actions"]==list(c.ACTIONS)
    if phase=="read":
        prev=seal(home,group,"buy",d["parent"])
        assert prev["inputs"]==d["inputs"]
        assert all(x["weights"]==y["weights"]for x,y in zip(d["runs"],prev["runs"]))
    else:assert d["parent"]==d["inputs"]
    return d


def index(home,group,phase,key):
    prior=None
    if phase=="buy":hashcode=key
    else:
        prior=seal(home,group,"buy",key)
        hashcode=prior["inputs"]
    return db.inventory(home,group,hashcode),hashcode,prior


def stagefile(home,group,phase,i,t,label):
    return folder(home,group,phase)/str(i)/(t+"_"+label+".npz")


def archive(home,i,t,label,commit):
    path=stagefile(home,commit["group"],commit["phase"],i,t,label)
    return ar.load(path,commit["runs"][i]["files"][path.stem])


def reference(home,group,label,j):
    return folder(home,group,"reference")/(label+"_"+str(j)+".npz")


def join(pilot,extra):
    return np.concatenate([pilot,extra],-1)


def refs(home,group,i,key):
    configure()
    manifest,hashcode,order=index(home,group,"read",key)
    jobs=[(p,d,g,j)for p,d,g in db.plans(group)for j in range(3)]
    for p,d,g,j in jobs[i::8]:
        label=db.label(p,d,g)
        path=reference(home,group,label,j)
        pilot=db.data(home,group,manifest,p,d,g,"pilot")
        values=db.data(home,group,manifest,p,d,g,"extra")[:,:,j]
        if not path.with_suffix(".json").exists():
            out=c.baseline(join(pilot,values),g,j)
            sha=save(path,ref=out)
            ar.put(path.with_suffix(".json"),dict(file=sha,parent=key))
        result=ar.get(path.with_suffix(".json"))
        assert result["file"]==ar.stamp(path)and result["parent"]==key
        print("complete",group,i,label,j,flush=True)
    print("end",i,flush=True)


def ready(home,group,label,j,key):
    f=reference(home,group,label,j)
    stop=time.time()+1800
    while not f.with_suffix(".json").exists():
        if time.time()>stop:raise TimeoutError(f.name)
        time.sleep(1.)
    card=ar.get(f.with_suffix(".json"))
    assert card["parent"]==key
    return ar.load(f,card["file"])["ref"]


def acquire(g,h,p,model):
    devices=lambda q:torch.as_tensor(q,device="cuda")
    actions,risk,coeff=c.buy(g,devices(h),devices(p),model)
    fixed=np.broadcast_to(np.arange(3,dtype="B"),(*p.shape[:2],3))
    full=np.concatenate([actions.cpu().numpy(),c.bayes(p,g),fixed],-1)
    return dict(action=full,risk=risk.cpu().numpy(),coeff=coeff.cpu().numpy())


def predict(g,h,v,model,j):
    devices=lambda a:torch.as_tensor(a,device="cuda")
    field,audit=c.read(g,j,devices(h),devices(v),model)
    return field.cpu().numpy(),audit.cpu().numpy()


@torch.no_grad()
def run(home,group,i,phase,key):
    configure()
    assert torch.cuda.device_count()==1 and "A800"in torch.cuda.get_device_name()
    raw,inputkey,bought=index(home,group,phase,key)
    weights,records=c.weights(home,i)
    if bought:assert bought["runs"][i]["weights"]==weights
    root=folder(home,group,phase)/str(i)
    files={}
    cost=[]
    for t in TICKS:
        model=c.build(home,i,t,phase)
        for p,d,g in db.plans(group):
            label=db.label(p,d,g)
            f=stagefile(home,group,phase,i,t,label)
            start=clock("cuda")
            def get(k):return db.data(home,group,raw,p,d,g,k)
            h,free=get("history"),get("pilot")
            if phase=="buy":out=acquire(g,h,free,model)
            else:
                block=get("extra")
                fields=[]
                signals=[]
                for j in range(3):
                    v=join(free,block[:,:,j])
                    val,sig=predict(g,h,v,model,j)
                    fields.append(np.concatenate([val,ready(home,group,label,j,key)],-2))
                    signals.append(sig)
                out=dict(field=np.stack(fields,2),signal=np.stack(signals,2))
                if group!="field":
                    # Additional controls are never passed to a policy.
                    extras=[]
                    for j in range(3,6):
                        z=torch.as_tensor(join(free,block[:,:,j]),device="cuda")
                        extras.append((.25*c.h.shape(c.h.scatter(z,1)[0],1)).cpu().numpy())
                    out.update(controls=np.stack(extras,2))
            c.validate(out,phase)
            sha=save(f,**out)
            files[f.stem]=sha
            cost.append(dict(slot=i,clock=t,phase=phase,record=p,stride=d,gap=g,
                    size=free.shape[0]*free.shape[1],seconds=clock("cuda")-start,sha=sha))
            print("complete",group,i,t,label,round(cost[-1]["seconds"],3),flush=True)
    table(root/"cost.csv",cost)
    table(root/"fits.csv",records)
    ar.put(root/"proof.json",dict(inputs=inputkey,parent=key,slot=i,group=group,phase=phase,
        files=files,weights=weights,cost=ar.stamp(root/"cost.csv"),fits=ar.stamp(root/"fits.csv")))
    print("end",i,flush=True)


def collect(home,group,phase,key):
    raw,inputkey,bought=index(home,group,phase,key)
    root=folder(home,group,phase)
    runs=[]
    for i in SLOTS:
        folder0=root/str(i)
        d=ar.get(folder0/"proof.json")
        assert (d["slot"],d["group"],d["phase"],d["inputs"],d["parent"])==(i,group,phase,inputkey,key)
        assert d["weights"]==c.weights(home,i)[0]
        if bought:assert d["weights"]==bought["runs"][i]["weights"]
        assert len(d["files"])==len(TICKS)*len(list(db.plans(group)))
        for name,v in d["files"].items():assert ar.stamp(folder0/(name+".npz"))==v
        for q in ("fits","cost"):assert d[q]==ar.stamp(folder0/(q+".csv"))
        runs.append(d)
    f=root/"seal.json"
    ar.put(f,dict(inputs=inputkey,parent=key,runs=runs,group=group,phase=phase,
          readers=c.READERS,actions=c.ACTIONS))
    print("sealed",group,phase,ar.stamp(f),flush=True)


if __name__=="__main__":
    job,i,path,group,phase,key=sys.argv[1:]
    if i=="collect":collect(Path(path),group,phase,key)
    elif phase=="reference":refs(Path(path),group,int(i),key)
    else:run(Path(path),group,int(i),phase,key)
