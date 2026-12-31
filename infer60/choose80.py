"""Source-only tuning with joint verification of budget and stream pairing."""
import torch,sys
from pathlib import Path
from collections import defaultdict
import numpy as np
from reach53.budget import RATES
from . import train80 as tr,pencil80 as pc,early80 as e,network80 as n
from .registry import ar,table,SLOTS

CLOCKS=("fixed","time","early")
SELECTION="selected80a"


def path(home,i,arm,r,clock):
    job=e.EARLY if clock=="early"else (tr.FIT if arm in n.ARMS else e.LONG)
    return tr.make_path(home/job,i,arm,r)


def ledger(home,arms,clocks=CLOCKS):
    draws=defaultdict(set)
    source=defaultdict(set)
    unique=set()
    for arm in arms:
        for clk in clocks:
            for r,lr in enumerate(RATES):
                for i in SLOTS:
                    p=path(home,i,arm,r,clk)
                    d=ar.get(p.with_suffix(".json"))
                    s=d["stats"]
                    assert (d["slot"],d["rate"],s["model"],s["seed"],s["lr"],s["batch"])==(
                           i,r,arm,tr.SEED+i,lr,tr.BATCH)
                    assert d["sha"]==ar.stamp(p.with_suffix(".pt"))
                    if clk=="time":
                        assert s["limit"]==tr.LIMIT
                        assert s["used"]["time"]==max(z for z in s["history"]if z[1]<=tr.LIMIT)
                    if clk=="fixed":assert s["used"]["fixed"][0]==tr.UPDATES
                    source[i].add((d["train"],d["valid"]))
                    draws[i,clk=="early"].add(s["draw"])
                    for tag in (e.CUTS if clk=="early"else [clk]):
                        step,stamp=s["used"][str(tag)]
                        z=d["loss"][str(tag)]
                        assert len(z)==2 and np.isfinite(z).all()
                        assert stamp>0 and (clk!="early"or int(tag)==step)
                        yield dict(slot=i,arm=arm,clock=clk,tag=str(tag),rate=r,lr=lr,seed=s["seed"],
                             run=p.name+("_early"if clk=="early"else "_long"),params=s["parameters"],
                             updates=step,seconds=stamp,total=s["seconds"],setup=s["setup"],
                             input_seconds=d["prepare"],memory=s["peak_bytes"],
                             loss14=z[0],loss4=z[1],loss=.5*sum(z),train=d["train"],valid=d["valid"],
                             draw=s["draw"],weights=d["sha"])
    assert all(len(z)==1 for z in [*draws.values(),*source.values()])
    assert len(source)==8 and len(set(next(iter(z))[0]for z in source.values()))==8


def select(home,root,arms=e.ARMS,clocks=CLOCKS):
    rows=list(ledger(home,arms,clocks))
    table(root/"fits.csv",rows)
    chosen={}
    slim=[]
    for arm in arms:
        chosen[arm]={}
        for clk in clocks:
            candidates=defaultdict(list)
            for row in rows:
                if (row["arm"],row["clock"])==(arm,clk):
                    candidates[row["rate"],row["tag"]].append(row)
            assert len(candidates)==3*(4 if clk=="early"else 1)
            assert all(len(z)==8 for z in candidates.values())
            (rate,tag),best=min(candidates.items(),key=lambda v:(
                np.mean([r["loss"]for r in v[1]]),v[0]))
            assert [z["slot"]for z in best]==list(SLOTS)
            chosen[arm][clk]=dict(rate=rate,tag=tag,sha=[r["weights"]for r in best])
            val=lambda k:float(np.mean([r[k]for r in best]))
            slim.append(dict(arm=arm,clock=clk,lr=RATES[rate],tag=tag,seconds=val("seconds"),
                       loss14=val("loss14"),loss4=val("loss4"),loss=val("loss"),
                       updates=val("updates"),compute_hours=sum(
                       {x["run"]:x["total"] for v in candidates.values()for x in v}.values())/3600.))
            print(arm,clk,rate,tag,round(val("loss"),4),round(val("seconds"),2))
    table(root/"selected.csv",slim)
    ar.put(root/"weights.json",dict(fits=ar.stamp(root/"fits.csv"),choice=chosen))
    print("locked",ar.stamp(root/"weights.json"),flush=True)


def models(home,i,clk,key,device="cuda",dirname=SELECTION):
    f=home/dirname/"weights.json"
    assert ar.stamp(f)==key
    chosen=ar.get(f)["choice"]
    out={}
    for name in chosen:
        fit=chosen[name][clk]
        p=path(home,i,name,fit["rate"],clk).with_suffix(".pt")
        assert ar.stamp(p)==fit["sha"][i]
        tag=int(fit["tag"])if clk=="early"else clk
        obj=torch.load(p,map_location="cpu",weights_only=True)
        m=pc.make(name)
        m.load_state_dict(obj[tag],strict=True)
        out[name]=m.eval().to(device)
    return out


if __name__=="__main__":
    job,place,*mode=sys.argv[1:]
    if mode==["base"]:select(Path(place),Path(job),n.ARMS,CLOCKS[:2])
    elif mode==["long"]:select(Path(place),Path(job),e.ARMS,CLOCKS[:2])
    else:select(Path(place),Path(job))
