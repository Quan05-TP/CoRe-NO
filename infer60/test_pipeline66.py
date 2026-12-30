"""Standalone synthetic integration test. Always uses a fresh temporary root.

Exercises production lock and seal verification, per-arm GPFS serialization,
independent field audit, multi-index bootstrap, reporting and ZIP export. Uses
fake checkpoints and predictions, two small clusters per test panel, and a
reduced number of resamples. No state is imported from a project run.
"""
import sys,tempfile
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from . import ledger66 as L,orders66 as O,forecast66 as F,reduce66 as R
from . import statistics66 as S,report66 as P,audit66 as A
from .registry import ar,table,save,thefile
from reach53.budget import configure

DRAWS=17


def fake(home,rng):
    reg={}
    for p in L.PANELS:
        n=6
        members=[4,2]
        L.COUNTS[p]=n
        L.EXCLUDED[p]=0
        L.UNITS[p]=2
        pilot=rng.standard_normal((n,2,27)).astype("f")
        extra=rng.standard_normal((n,2,6,48)).astype("f")
        y=rng.standard_normal((n,16))
        cluster=np.repeat(np.arange(len(members)),members)
        raw=home/L.SPLIT/(p+".json")
        ar.put(raw,dict(test=True,panel=p))
        reg[p]=dict(count=n,groups=len(members),members=members,excluded=0,origin=ar.stamp(raw),
             pilot=save(thefile(home/"pilot66a",p),v=pilot),extra=save(thefile(home/"extra66a",p),v=extra),
             answer=save(thefile(home/"answer66a",p),y=y,cluster=cluster,time=np.arange(n)%2))
    f=home/L.SPLIT/"manifest.json"
    ar.put(f,dict(panels=reg,gaps=L.GAPS,previous=L.PREVIOUS))
    for mod in (L,O,F,P):mod.REGISTER=ar.stamp(f)
    return L.split(home)


def accounting(home,slot):
    tickets=[]
    for m in L.TRAINED:
        tickets.append(dict(stage="read",method=m,reader_tick="both",sha=m,source="bank",assignments=slot))
    for t in L.TICKS:
        for k in L.LEARN:
            tickets.append(dict(stage="choose",method=k,reader_tick=t,sha=k,source="choice",assignments=slot))
    return tickets,[dict(clock=t,regime="source",source_rule=[1,2,3]) for t in L.TICKS]


def book(home,rng):
    constant={}
    for slot in L.SLOTS:
        rows,trials=accounting(home,slot)
        d=home/L.ORD/str(slot)
        files={}
        times=[]
        for p,g,k in F.panels():
            n=L.COUNTS[p]
            common=constant.setdefault(k,rng.integers(0,6,size=(n,len(L.ANALYTIC))))
            for t in L.TICKS:
                a=rng.integers(0,6,size=(n,len(L.STRATEGY)),dtype="u1")
                a[:,len(L.LEARN):len(L.LEARN)+6]=np.arange(6)
                a[:,L.STRATEGY.index("Source")]=3 if g==14 else 1
                a[:,-len(L.ANALYTIC):]=common
                h=np.zeros((n,20))
                h[np.arange(n),a[:,0]]=1.
                h[np.arange(n),6+a[:,0]]=1.
                files[t+k]=save(thefile(d,t+k),picks=a,benefit=h)
                times.append(dict(slot=slot,n=n,gap=g,clock=t,**dict.fromkeys(L.LEARN,.001)))
        ar.put(d/"order.json",dict(slot=slot,split=L.REGISTER,files=files,weights=L.hashlist(rows),timing=times))
    with patch.object(O,"receipts",accounting):O.commit(home)
    key=ar.stamp(home/L.ORD/"locked.json")
    L.locked(home,key)
    return key


def responses(home,reg,key,rng):
    scales={}
    for p,g,k in F.panels():
        x,s=F.inputs(home,p,g,reg)
        scales[k]=ar.sha(s.tobytes())
        for j in range(6):
            f=F.refpath(home,p,g,j)
            q={name:rng.normal(size=(len(x),16)).astype("f")for name in L.LINEAR}
            q["Zero"]*=0
            h=save(f.with_suffix(".npz"),**q)
            ar.put(f,dict(panel=p,gap=g,action=j,lock=key,sha=h,units=scales[k]))
    for slot in L.SLOTS:
        for tick in L.TICKS:
            for m in L.TRAINED:
                root=F.folder(home,slot,tick,m)
                files={}
                timing=[]
                for p,g,k in F.panels():
                    n=L.COUNTS[p]
                    def draw():return rng.normal(size=(n,6,16)).astype("f")
                    x={"pred":draw()}
                    if m=="Gradient":x.update({z:draw()for z in L.WAVE+L.BOUNDARY})
                    if m==L.PRIMARY:x.update(audit=rng.random((n,6,len(F.CHANNELS))))
                    files[k]=save(thefile(root,k),**x)
                    timing.append(dict(reader=m,n=n*6,seconds=.01,boundary=.02,wave=.02))
                ar.put(root/"proof.json",dict(slot=slot,clock=tick,name=m,weight=m,lock=key,units=scales,
                              files=files,timing=timing))
    F.seal(home,key)
    proof=ar.stamp(home/L.FORE/"sealed.json")
    L.sealed(home,proof)
    return proof

def scoring(home,proof,rng):
    reg=L.split(home)
    doc,lock=L.sealed(home,proof)
    for slot in L.SLOTS:
        records={k:[]for k in ("diagnostics","bins","plans","strata")}
        folder=home/L.RED/str(slot)
        files={}
        for p,g,k in F.panels():
            raw,idx=R.labels(home,reg,p)
            y=torch.from_numpy(raw["y"])
            s=torch.from_numpy(F.inputs(home,p,g,reg)[1])
            for t in L.TICKS:
                b=L.pick(home,lock,slot,t,g,p)
                a=torch.from_numpy(b["picks"]).long()
                pred,q=F.frames(home,p,g,slot,t,doc)
                x=torch.from_numpy(np.stack([pred[m]for m in L.MODEL],1))*s[:,None]
                e,paid,block=R.risks(x,y,a,idx,L.UNITS[p])
                ctx=dict(clock=t,gap=g,panel=p,slot=slot)
                z,bins,plans,sub=R.measures(ctx,x,y,a,e,paid,torch.from_numpy(b["benefit"]),
                                       torch.from_numpy(q),raw["time"])
                for f,items in zip(records,([z],bins,plans,sub)):records[f].extend(items)
                files[t+k]=save(thefile(folder,t+k),**{f:v.numpy()for f,v in block.items()})
        extra={}
        for f,rows in records.items():
            path=folder/(f+".csv")
            table(path,rows)
            extra[f]=ar.stamp(path)
        ar.put(folder/"proof.json",dict(seal=proof,slot=slot,files=files,extras=extra))
        A.run(home,home/L.INDEPENDENT,slot,proof)


def stats(home,key):
    cost=S.cost_grid(home,key)
    S.DRAWS=P.DRAWS=DRAWS
    seed,plan=S.weights(draws=DRAWS)
    assert np.array_equal(plan["Air"],plan["Ocean"]) and not np.array_equal(plan["Drop"],plan["Air"])
    for slot in L.SLOTS:
        g=L.GAPS[slot//4]
        t=L.TICKS[(slot%4)//2]
        views=("joint",)if slot%2 else ("paid","decision",*L.NAMES)
        raw={p:S.batch(home,p,t,g,key)for p in L.PANELS}
        info={}
        root=home/L.STATS/str(slot)
        for view in views:
            score=np.stack([S.compute(raw[p],view,seed,plan[p],"cpu")for p in L.PANELS])
            ranks,effects,seeds=S.evaluate(view,t,g,score,cost)
            influence=[]
            if view in S.VIEWS:
                for p in L.PANELS:influence.extend(S.deletion(raw[p],view,g,t,p))
            for f,data in (("ranks",ranks),("effects",effects),("seeds",seeds),("influence",influence)):
                if not data:continue
                file=root/(view+"_"+f+".csv")
                table(file,data)
                info[file.name]=ar.stamp(file)
        ar.put(root/"proof.json",dict(seal=key,slot=slot,gap=g,clock=t,files=info,prng=S.PRNG,
             draws=DRAWS,cost=cost,views=views,inputs=[ar.stamp(home/L.RED/str(j)/"proof.json")for j in L.SLOTS]))
    P.run(home,key)


def test():
    configure()
    rng=np.random.default_rng(651939)
    with tempfile.TemporaryDirectory(prefix="h66_synthetic_")as temp:
        home=Path(temp)
        reg=fake(home,rng)
        key=book(home,rng)
        proof=responses(home,reg,key,rng)
        scoring(home,proof,rng)
        stats(home,proof)
        assert len(list(home.glob("results66_*.zip")))==1
        summary=ar.get(home/L.REPORT/"outcome.json")
        assert summary["draws"]==DRAWS
        print("synthetic66 PASS, no study inputs")


if __name__=="__main__":test()
