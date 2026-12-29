"""Release 2. Every call receives exactly one paid packet. Never load answers."""
from pathlib import Path
import sys,time
import numpy as np
import torch
from reach53.aperture import design,make_packet
from reach53.budget import configure,clock,purge
from reach53.horizon_forecast import references
from .registry import (ORD,PRED,OBS,TICKS,READERS,SLOTS,NEURAL,PRIMARY,LINEAR,ARMS,
                       GAPS,PANELS,valid,snapshot,thefile,ar,gaps,N,save,CTRL,SOLVER,table)
from .data import layout
from .orders import pilot
from .fit import load
from .pencil import TAGS

FIELD=("p_direction","p_improve","saved_index","slope_at_zero","spread",
       "magnitude","foundation","mix_concentrate","evidence","coefficient",
       "free","identity","drift","laplace","band","biharmonic")


def packets(home,p,reg):
    x=pilot(home,p,reg)
    extra=ar.load(thefile(home/"extra60a",p),reg[p]["extra"])
    assert set(extra)=={"x"}
    blocks=extra["x"]
    assert blocks.shape==x.shape[:2]+(N,48)
    result=[]
    for i,g in enumerate(gaps(p)):
        a=[]
        for j in range(N):
            v=np.column_stack((x[i],blocks[i,:,j]))
            a.append(make_packet(v,j,g,np.ones(len(v))))
        result.append(np.stack(a,1))
    return np.stack(result)


def folder(home,slot,tick,name):
    if name in LINEAR:return home/PRED/"analytic"/name
    assert name in NEURAL
    return home/PRED/tick/str(slot)/name


def rms(a):
    return a.square().mean(-1,True).sqrt()


def extract(net,v,groups):
    q=net.path(v)
    z=q["dc"]+q["unit"]*q["estimate"]
    weights=q["weights"]
    info=torch.cat([q["aux"][:,:2].sigmoid(),q["aux"][:,2:].tanh(),q["derivative"][:,:1],
                    q["spread"],rms(q["estimate"]),rms(q["anchor"]/q["unit"]),
                    weights.square().sum(1,True),(q["evidence"]*weights).sum(1,True),
                    (q["slope"]*weights).sum(1,True),weights@groups],1)
    assert info.shape==(len(v),len(FIELD))
    return torch.cat([z,info],1)


def group_matrix(net,device):
    return torch.tensor([[float(tag==s)for s in TAGS]for scale,tag,i in net.pencil.specs],
                        device=device)


@torch.no_grad()
def run(home,slot,key):
    configure()
    assert torch.cuda.device_count()==1 and "A800"in torch.cuda.get_device_name()
    torch.cuda.set_per_process_memory_fraction(.74)
    rec=snapshot(home,key)
    reg=valid(home,rec["split"])
    batches={p:torch.tensor(packets(home,p,reg),device="cuda")for p in PANELS}
    for tick in TICKS:
        for name in NEURAL:
            dest=folder(home,slot,tick,name)
            meta=dest/"proof.json"
            weight=rec["weights"][str(slot)][name]
            if not meta.exists():
                purge()
                fn=home/(SOLVER if name in ARMS else CTRL)
                net,doc=load(fn,slot,name,tick)
                assert doc["file"]==weight
                example=batches[PANELS[0]].reshape(-1,77)[:512]
                groups=group_matrix(net,"cuda")if name==PRIMARY else None
                for _ in range(6):net(example)
                # Benchmark deployment-only calls. Reporting diagnostics is
                # excluded and timed separately from predictor throughput.
                timing=[]
                for _ in range(5):
                    begin=clock("cuda")
                    for _ in range(12):net(example)
                    timing.append((clock("cuda")-begin)/12.)
                got={}
                lat={}
                for p,b in batches.items():
                    begin=clock("cuda")
                    fn=(lambda v:extract(net,v,groups)) if name==PRIMARY else net
                    pred=torch.cat([fn(v)for v in b.reshape(-1,77).split(512)])
                    lat[p]=clock("cuda")-begin
                    out=pred.cpu().numpy().reshape(*b.shape[:3],-1)
                    assert out.shape[3]==16+(len(FIELD) if name==PRIMARY else 0)
                    content={"pred":out[:,:,:,:16].copy()}
                    if name==PRIMARY:content["diagnostics"]=out[:,:,:,16:].copy()
                    got[p]=save(thefile(dest,p),**content)
                ar.put(meta,dict(slot=slot,tick=tick,name=name,weight=weight,lock=key,outputs=got,
                                 elapsed=lat,seconds512=float(np.median(timing))))
                del net,fn
            m=ar.get(meta)
            assert (m["slot"],m["tick"],m["name"],m["weight"],m["lock"])==(slot,tick,name,weight,key)
            print("complete",slot,tick,name,round(sum(m["elapsed"].values()),2),flush=True)
    print("end",slot,flush=True)


def linear(home,idx,key):
    configure()
    if idx>=len(PANELS):
        print("end",idx,flush=True)
        return
    p=PANELS[idx]
    rec=snapshot(home,key)
    reg=valid(home,rec["split"])
    v=packets(home,p,reg)
    paths=home/PRED/"analytic"
    meta=paths/(p+".json")
    if not meta.exists():
        out={name:np.empty(v.shape[:3]+(16,),"f")for name in LINEAR}
        physical={name:np.empty_like(out[name])for name in LINEAR}if p=="Maxwell"else {}
        t=time.monotonic()
        for i,g in enumerate(gaps(p)):
            for j,plan in enumerate(design(g)):
                x=v[i,:,j,:75]
                for name,data in references(x,plan).items():out[name][i,:,j]=data
                if physical:
                    for name,data in references(x,layout(p,g)[j]).items():physical[name][i,:,j]=data
                print("ref",p,g,j,round(time.monotonic()-t,3),flush=True)
        files={}
        for name in LINEAR:
            d={"pred":out[name]}
            if physical:d["native"]=physical[name]
            files[name]=save(thefile(paths/name,p),**d)
        ar.put(meta,dict(panel=p,lock=key,outputs=files,seconds=time.monotonic()-t))
    assert ar.get(meta)["lock"]==key
    print("end",idx,flush=True)


def seal(home,key):
    rec=snapshot(home,key)
    reg=valid(home,rec["split"])
    base=home/PRED
    inventory={}
    timing=[]
    count=0
    for p in PANELS:
        for role in ("pilot","extra"):
            assert ar.stamp(thefile(home/(role+"60a"),p))==reg[p][role]
        d=ar.get(base/"analytic"/(p+".json"))
        assert d["lock"]==key and d["panel"]==p and set(d["outputs"])==set(LINEAR)
        for name,s in d["outputs"].items():
            assert ar.stamp(thefile(base/"analytic"/name,p))==s
            inventory[f"ref/{name}/{p}"]=s
            count+=1
    for slot in SLOTS:
        for tick in TICKS:
            for name in NEURAL:
                path=folder(home,slot,tick,name)
                x=ar.get(path/"proof.json")
                assert x["lock"]==key and x["name"]==name and x["tick"]==tick and x["slot"]==slot
                assert x["weight"]==rec["weights"][str(slot)][name] and set(x["outputs"])==set(PANELS)
                timing.append(dict(slot=slot,tick=tick,method=name,milliseconds512=1000*x["seconds512"],
                                  replay_seconds=sum(x["elapsed"].values())))
                for p in PANELS:
                    h=ar.stamp(thefile(path,p))
                    assert h==x["outputs"][p]
                    inventory[f"{slot}/{tick}/{name}/{p}"]=h
                    count+=1
    assert len(inventory)==count==len(PANELS)*(len(LINEAR)+2*len(SLOTS)*len(NEURAL))
    table(base/"latency.csv",timing)
    dest=base/"sealed.json"
    ar.put(dest,dict(lock=key,split=rec["split"],inventory=inventory,diagnostics=FIELD,
                     latency=ar.stamp(base/"latency.csv")))
    print("sealed",count,ar.stamp(dest),flush=True)


def get(home,rec,slot,tick,name,p):
    prefix="ref"if name in LINEAR else f"{slot}/{tick}"
    key=rec["inventory"][f"{prefix}/{name}/{p}"]
    return ar.load(thefile(folder(home,slot,tick,name),p),key)


if __name__=="__main__":
    job,slot,root,key=sys.argv[1:]
    if job=="seal":seal(Path(root),key)
    elif job=="analytic60a":linear(Path(root),int(slot),key)
    else:
        assert job==PRED
        run(Path(root),int(slot),key)
