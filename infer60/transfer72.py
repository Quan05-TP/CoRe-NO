"""Commit purchases before optional values and predictions before answers."""
import time,sys
from pathlib import Path
import numpy as np
import torch
from reach53.budget import configure, clock, purge
from reach53.horizon_forecast import kernels,traces,references
from . import laws72 as public,book70 as b,compare70 as models,readout70 as read
from . import lock70, support70 as support, orders69
from .book70 import ar, save, checked, SLOTS, TICKS
from . import compare72 as trial
from .compare72 import READERS,ACTIONS
from .laws72 import key as tag, PLANS, END, COUNT
from .roles71 import WEIGHTS

ORDER="order72a"
SUP="support72a"
REF="reference72a"
FORE="read72a"
STAGES=(ORDER,FORE)


def path(home,stage,i,t,s,g):
    assert stage in STAGES and i in SLOTS and t in TICKS
    return home/stage/str(i)/(t+tag(s,g)+".npz")


def file(home,stage,key):
    d=checked(home/stage/"seal.json",key)
    assert d["stage"]==stage and d["weights"]==WEIGHTS
    assert tuple(d["readers"])==READERS and tuple(d["actions"])==ACTIONS
    if stage==FORE:
        parent=file(home,ORDER,d["parent"])
        assert d["raw"]==parent["raw"]
    else:assert d["raw"]==d["parent"]
    assert len(d["slots"])==8
    return d


def load(home,commit,i,t,s,g):
    sha=commit["slots"][str(i)]["files"][t+tag(s,g)]
    return ar.load(path(home,commit["stage"],i,t,s,g),sha)


def public_input(home,book,s,g,device):
    pilot=public.get(home,book,s,g,"pilot")
    h=public.get(home,book,s,g,"history")
    x,y=b.data.gather(torch.as_tensor(h,device=device),g)
    return torch.as_tensor(pilot,device=device),x,y,torch.as_tensor(h,device=device)


def baseline(home,s,g,a):
    return home/REF/(tag(s,g)+"_"+str(a)+".npz")


def verify_ref(home,s,g,a,key):
    path=baseline(home,s,g,a)
    end=time.monotonic()+1200
    receipt=path.with_suffix(".json")
    while not receipt.exists():
        if time.monotonic()>=end:raise TimeoutError(path.name)
        time.sleep(.5)
    rec=ar.get(receipt)
    assert rec["parent"]==key and rec["id"]==path.name and ar.stamp(path)==rec["sha"]
    return rec["sha"]

def analytical(home,stage,i,key):
    assert stage in (SUP,REF) and i in SLOTS
    raw=key if stage==SUP else file(home,ORDER,key)["raw"]
    book=public.inventory(home,raw)
    root=home/stage
    root.mkdir(parents=True,exist_ok=True)
    if stage==SUP:
        s,g=PLANS[i//2]
        rule=support.CPU[i%2]
        p=root/(tag(s,g)+"_"+rule+".npz")
        rec=p.with_suffix(".json")
        if not rec.exists():
            h=public.get(home,book,s,g,"history")
            z=h[:,b.source_book("Cavity",g)[1]].reshape(-1,6,75)
            out=[]
            for a,plan in enumerate(b.design(g)):
                v,u=b.replay.units(z[:,a])
                fn=kernels if rule=="AKR" else traces
                y=fn(v.astype("d"),plan)[rule].astype("f")*u
                out.append(y.reshape(-1,32,16))
            h=save(p,field=np.stack(out,2))
            ar.put(rec,dict(parent=key,id=p.name,sha=h))
        assert ar.get(rec)["parent"]==key and ar.get(rec)["sha"]==ar.stamp(p)
        print("complete",i,p.name,flush=True)
    else:
        for j,(s,g)in enumerate(PLANS):
            for a in range(6):
                if (j*6+a)%8!=i:continue
                p=baseline(home,s,g,a)
                if not p.with_suffix(".json").exists():
                    pilot=public.get(home,book,s,g,"pilot")
                    extra=public.get(home,book,s,g,"extra")[:,:,a]
                    v,u=b.replay.units(np.concatenate((pilot,extra),-1).reshape(-1,75))
                    series=references(v,b.design(g)[a])
                    assert tuple(series)==models.ORIGINAL_LINEAR
                    arr=np.stack(list(series.values()),1).astype("f")*u[:,None]
                    h=save(p,field=arr)
                    ar.put(p.with_suffix(".json"),dict(parent=key,id=p.name,sha=h))
                verify_ref(home,s,g,a,key)
                print("complete",i,p.name,flush=True)


def prior(home,s,g,raw):
    hist={}
    for k in support.CPU:
        p=home/SUP/(tag(s,g)+"_"+k+".npz")
        r=ar.get(p.with_suffix(".json"))
        assert r["parent"]==raw and r["id"]==p.name
        hist[k]=ar.load(p,r["sha"])["field"]
    return hist


def validate(d,stage,n):
    trial.confirm(d,n,stage==ORDER)


@torch.no_grad()
def predict(home,key,raw,s,g,pilot,x,y,h,book,core,legacy,states,new):
    extra=torch.as_tensor(public.get(home,book,s,g,"extra"),device=x.device)
    q=torch.cat((pilot[:,:,None].expand(-1,-1,6,-1),extra),-1).contiguous()
    v=[read.read(g,a,x[:,:,a],y,q[:,:,a],core)[0] for a in range(6)]
    field=torch.stack(v,1).cpu().numpy()
    turns=[trial.read(g,h[j:j+64],x[j:j+64],y[j:j+64],q[j:j+64],new)
           for j in range(0,len(x),64)]
    proposal,rec=zip(*turns)
    aux=torch.cat(rec,0).cpu().numpy()
    pred=torch.cat(proposal,0).cpu().numpy()
    def observe(a):
        h=verify_ref(home,s,g,a,key)
        return ar.load(baseline(home,s,g,a),h)["field"]
    old=models.evaluate(g,x,y,q,legacy,states,prior(home,s,g,raw),observe)
    return dict(field=np.concatenate((pred,field,old),2),audit=aux)

@torch.no_grad()
def run(home,stage,i,key):
    assert i in SLOTS and stage in STAGES and torch.cuda.device_count()==1
    assert "A800" in torch.cuda.get_device_name()
    raw=key if stage==ORDER else file(home,ORDER,key)["raw"]
    book=public.inventory(home,raw)
    weights=b.proof(home,i)[0]
    assert weights==b.registered(home,WEIGHTS,b.PURCHASE)["slots"][str(i)]["weights"]
    new_weights=trial.scores(home,i)[0]
    if stage==FORE:assert new_weights==file(home,ORDER,key)["slots"][str(i)]["new"]
    root=home/stage/str(i)
    root.mkdir(parents=True,exist_ok=True)
    state={g:(orders69.constructs(g,"cuda") if stage==ORDER else models.controls(g,"cuda"))
           for g in public.GAPS}
    files={}
    timing=[]
    for t in TICKS:
        purge()
        new=trial.init(home,i,t,stage==ORDER)
        if stage==ORDER:
            pack=support.initialize(home,i,t,"cuda")
        else:
            core=read.restore(home,i,t,"cuda")
            legacy=models.prepare(home,i,t,weights["source"],"cuda")
        for s,g in PLANS:
            p=path(home,stage,i,t,s,g)
            f=p.with_suffix(".json")
            if not f.exists():
                pilot,x,y,h=public_input(home,book,s,g,"cuda")
                start=clock("cuda")
                if stage==ORDER:
                    a,v=lock70.decide(pack,g,x,y,pilot)
                    old=support.past_choices(pack,g,x,y,pilot,state[g])
                    turns=[trial.actions(g,h[j:j+64],x[j:j+64],y[j:j+64],pilot[j:j+64],new)
                           for j in range(0,len(x),64)]
                    ps,ev=zip(*turns)
                    data=dict(choice=np.column_stack((torch.cat(ps).cpu().numpy(),a,old)),
                              estimate=torch.cat(ev).cpu().numpy())
                else:data=predict(home,key,raw,s,g,pilot,x,y,h,book,core,legacy,state[g],new)
                elapsed=clock("cuda")-start
                n=len(pilot)*pilot.size(1)
                validate(data,stage,n)
                sha=save(p,**data)
                ar.put(f,dict(parent=key,weights=weights,new=new_weights,sha=sha,stage=stage,id=p.name,
                   time=dict(slot=i,clock=t,panel=s,gap=g,n=n,seconds=elapsed)))
                del data
            d=ar.get(f)
            assert d["parent"]==key and d["stage"]==stage and d["weights"]==weights
            assert d["new"]==new_weights
            assert d["id"]==p.name and d["sha"]==ar.stamp(p)
            files[p.stem]=d["sha"]
            timing.append(d["time"])
            print("complete",i,p.stem,round(d["time"]["seconds"],3),flush=True)
    assert len(files)==8
    ar.put(root/"proof.json",dict(weights=weights,new=new_weights,parent=key,stage=stage,
                  slot=i,timing=timing,files=files))


def seal(home,stage,key):
    raw=key if stage==ORDER else file(home,ORDER,key)["raw"]
    book=public.inventory(home,raw)
    frozen=b.registered(home,WEIGHTS,b.PURCHASE)
    log=[]
    slots={}
    fixed={}
    for s,g in PLANS:
        prior(home,s,g,raw)
        if stage==FORE:
            for a in range(6):
                fixed[tag(s,g)+"/"+str(a)]=verify_ref(home,s,g,a,key)
    for i in SLOTS:
        d=ar.get(home/stage/str(i)/"proof.json")
        assert d["stage"]==stage and d["slot"]==i and d["parent"]==key
        assert d["weights"]==frozen["slots"][str(i)]["weights"]
        assert d["new"]==trial.scores(home,i)[0]
        if stage==FORE:assert d["new"]==file(home,ORDER,key)["slots"][str(i)]["new"]
        assert len(d["files"])==len(d["timing"])==8
        slots[str(i)]=d
        log.extend(d["timing"])
        for t in TICKS:
            for s,g in PLANS:
                vals=load(home,dict(slots=slots,stage=stage),i,t,s,g)
                validate(vals,stage,COUNT)
                del vals
        print("verified",i,flush=True)
    cost=home/stage/"cost.csv"
    b.table(cost,log)
    f=home/stage/"seal.json"
    ar.put(f,dict(parent=key,raw=raw,stage=stage,slots=slots,weights=WEIGHTS,readers=READERS,
               actions=ACTIONS,fixed=fixed,timing=ar.stamp(cost)))
    file(home,stage,ar.stamp(f))
    print("H72",stage,ar.stamp(f),flush=True)


if __name__=="__main__":
    cmd,index,folder,key=sys.argv[1:]
    home=Path(folder)
    configure()
    if cmd in ("lock","seal"):
        seal(home,ORDER if cmd=="lock"else FORE,key)
    else:
        if cmd in (SUP,REF):analytical(home,cmd,int(index),key)
        else:run(home,cmd,int(index),key)
        print("end",index,flush=True)
