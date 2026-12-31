"""Select a common clock and rate on independent source validation."""
from collections import defaultdict
import torch,sys
from pathlib import Path
import numpy as np
from reach53.budget import RATES
from . import train118 as tr,control118 as c,sequence81 as sim,source91 as twin
from .registry import ar,table,SLOTS

CLOCKS=("fixed","time","early")
SELECTION="selected118a"


def path(home,i,k,r,stage=tr.STAGE):
    return tr.tr.make_path(home/stage,i,k,r)


def source(home,i):
    refs=[]
    for role,count in sim.BLOCKS.items():
        for b in range(count):
            d=sim.verify(home/sim.SRC,i,role,b)
            assert d["node"]==i and d["role"]==role and d["number"]==b
            assert d["trajectories"]==128 and d["frames"]==37 and d["samples"]==2048
            refs.append(d)
    return refs


def inspect(home,i,k,r,stage=tr.STAGE):
    f=path(home,i,k,r,stage)
    p=f.with_suffix(".pt")
    d=ar.get(f.with_suffix(".json"))
    s=d["stats"]
    assert d["rows"]==list(tr.SIZE.values()) and ar.stamp(p)==d["sha"]
    assert (d["slot"],d["rate"],s["model"],s["seed"],s["lr"],s["batch"])==(
           i,r,k,tr.SEED+i,RATES[r],64)
    assert s["limit"]==tr.LIMIT and s["steps"]==tr.UPDATES
    assert s["used"]["time"]==max(p for p in s["history"]if p[1]<=tr.LIMIT)
    assert set(s["used"])==set(d["loss"])==set(map(str,(*tr.CUTS,"time")))
    assert all(u[0]+64==v[0]and u[1]<v[1]for u,v in zip(s["history"],s["history"][1:]))
    for t in map(str,(*tr.CUTS,"time")):
        step,tm=s["used"][t]
        val=d["loss"][t]
        assert len(val)==8 and np.isfinite(val).all()and tm>0
        assert [step,tm]in s["history"]and (t=="time"or int(t)==step)
        yield dict(slot=i,arm=k,rate=r,tag=t,lr=RATES[r],steps=step,seconds=tm,
                    setup=s["setup"],total=s["seconds"],prepare=d["prepare"],evaluation=d["evaluation"],
                    parameters=s["parameters"],peak=s["peak_bytes"],loss=float((sum(val[0:3])+sum(val[4:7]))/6.),
                    analytic14=val[0],numeric14=val[1],paired14=val[2],contrast14=val[3],analytic4=val[4],numeric4=val[5],
                    paired4=val[6],contrast4=val[7],
                    seed=s["seed"],weights=d["sha"],draw=s["draw"],train=d["train"],valid=d["valid"])


def build(home,dest,kind=tr.ARMS,stage=tr.STAGE):
    inventory=[r for i in SLOTS for r in source(home,i)]
    assert len(inventory)==448==len({r["seed"]for r in inventory})==len({r["sha"]for r in inventory})
    table(dest/"source.csv",inventory)
    twins=[]
    for i in SLOTS:
        for role,n in twin.N.items():
            for k in range(n):
                f,d=twin.verify(home,i,role,k)
                assert ar.stamp(f)==d["sha"]
                twins.append(d)
    assert len({v["first"]for v in twins})==len(twins)==160
    table(dest/"pairs.csv",twins)
    cached=[]
    keys=defaultdict(set)
    rows=[]
    for i in SLOTS:
        for k in kind:
            for r in range(3):
                for row in inspect(home,i,k,r,stage):
                    keys[i].add(tuple(row[z]for z in ("train","valid","draw")))
                    rows.append(row)
        assert len(keys[i])==1
        for role,n in tr.SIZE.items():
            f=home/tr.CACHE/str(i)/f"{role}.json"
            raw=ar.get(f)
            assert sum(v["rows"]for v in raw)==n
            for j,v in enumerate(raw):
                assert (v["slot"],v["role"],v["group"])==(i,role,j)
                assert ar.stamp(f.parent/f"{role}_{j}.npz")==v["sha"]
                cached.append(v)
    table(dest/"cache.csv",cached)
    anchors=[]
    for i in SLOTS:
        for role in tr.SIZE:
            for j,old,path,x,y in tr.m.tape(home,i,role):
                assert y["sha"]==ar.stamp(path/f"{role}_{j}.npz")
                rec=dict(y)
                rec.setdefault("constant",0)
                rec.setdefault("issues",rec["constant"])
                rec.setdefault("context","")
                anchors.append(rec)
        tr.m.anchor.anchor(home,i,"cpu")
    assert len(anchors)==8*180
    table(dest/"anchors.csv",anchors)
    a=set().union(*keys.values())
    assert len(a)==8 and len({x for z in a for x in z[:2]})==16
    table(dest/"fits.csv",rows)
    summary=[]
    choices={}
    for k in kind:
        chosen={}
        for clk in CLOCKS:
            options=defaultdict(list)
            for r in rows:
                if r["arm"]!=k:continue
                if clk=="fixed"and r["tag"]!=str(tr.UPDATES):continue
                if clk=="time"and r["tag"]!="time":continue
                if clk=="early"and r["tag"]=="time":continue
                options[r["rate"],r["tag"]].append(r)
            assert len(options)==(15 if clk=="early"else 3)
            assert all([t["slot"]for t in z]==list(SLOTS)for z in options.values())
            (idx,tag),values=min(options.items(),key=lambda v:(sum(z["loss"]for z in v[1]),v[0]))
            chosen[clk]=dict(rate=idx,tag=tag,sha=[r["weights"]for r in values])
            avg=lambda field:float(np.mean([r[field]for r in values]))
            summary.append(dict(arm=k,clock=clk,lr=RATES[idx],tag=tag,loss=avg("loss"),
                        updates=avg("steps"),seconds=avg("seconds"),parameters=avg("parameters"),
                        **{z:avg(z)for z in ("analytic14","numeric14","analytic4","numeric4","paired14","paired4","contrast14","contrast4")}))
            print(k,clk,tag,idx,round(avg("loss"),6),round(avg("seconds"),2),flush=True)
        choices[k]=chosen
    table(dest/"selected.csv",summary)
    ar.put(dest/"weights.json",dict(choice=choices,stage=stage,
         fits=ar.stamp(dest/"fits.csv"),source=ar.stamp(dest/"source.csv"),cache=ar.stamp(dest/"cache.csv"),
         pairs=ar.stamp(dest/"pairs.csv"),anchors=ar.stamp(dest/"anchors.csv")))
    print("locked",ar.stamp(dest/"weights.json"),flush=True)


def load(home,i,arm,r,tag,sha,device="cuda",stage=tr.STAGE):
    f=path(home,i,arm,r,stage).with_suffix(".pt")
    assert ar.stamp(f)==sha
    w=torch.load(f,map_location="cpu",weights_only=True)
    model=c.make(arm)
    model.load_state_dict(w[tag if tag=="time"else int(tag)],strict=True)
    return model.eval().to(device)


def models(home,i,clock,key,device="cuda",directory=SELECTION,names=None):
    f=home/directory/"weights.json"
    assert ar.stamp(f)==key
    d=ar.get(f)
    bank={}
    for k in (names or d["choice"]):
        row=d["choice"][k][clock]
        bank[k]=load(home,i,k,row["rate"],row["tag"],row["sha"][i],device,d["stage"])
    return bank


if __name__=="__main__":
    job,directory=sys.argv[1:]
    build(Path(directory),Path(job))
