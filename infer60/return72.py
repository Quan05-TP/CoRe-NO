"""Post-registration regression of H72 on all development panels.

Retain the old, already evaluated archives as development data. Use both
clocks, both gaps, all 8 seeds, and one model roster on every panel.
"""
from pathlib import Path
from collections import defaultdict
from functools import lru_cache
import sys,time
import torch,numpy as np
from reach53.budget import configure,purge
from . import book70 as b, readout70 as r70, roles71 as p71, transfer71 as r71
from . import compare72 as exp, transfer72 as tr, score72 as score, statistics72 as stats
from .registry import ar, save, table, TICKS, SLOTS
from .report69 import archive
from .report68 import average
from .reduce import cost
from .audit69 import norm2

OLD="531e3bdd520a0adb042d08e439c961eefaf7fd625a0818ef4a69bd165ca6f684"
PIV="01dc65b99309373f6eaffcec5f54eb884392370ed2e702efc5eb485d5074615a"
COMMIT="92d9b3d5711d5d95e6e3db57c8e3100d21d516b3680c9e62eaf27afe36702190"
ROOT="return72a"
PANELS=b.PANELS+("PIV1","PIV4")
PLANS=tuple((p,g)for p in PANELS for g in b.GAPS)
DEV="cuda"


def init(home):
    f=b.registered(home,OLD,b.FORECAST)
    c=b.registered(home,f["parent"],b.PURCHASE)
    u=r71.file(home,r71.FORE,PIV)
    d=r71.file(home,r71.ORDER,u["parent"])
    assert d["raw"]==u["raw"]
    return (f,c,b.identities(home),b.past.sealed(home,b.OLD)),(u,d,p71.manifest(home,u["raw"]))


def get(home,books,p,g,role):
    return b.arrays(home,books[0][2],p,g,role) if p in b.PANELS else p71.get(
        home,books[1][2],int(p[-1]),g,role)


def reader(home,books,i,t,p,g):
    if p in b.PANELS:
        f,a,inv,prior=books[0]
        x=b.load(home,a,i,t,p,g)["choice"]
        z=r70.assemble(home,i,t,p,g,f,inv,prior)[0]
    else:
        f,a,_=books[1]
        x=r71.load(home,a,i,t,int(p[-1]),g)["choice"]
        z=r71.load(home,f,i,t,int(p[-1]),g)["field"]
    assert x.shape[1]==len(b.ACTIONS)and z.shape[2]==len(b.READERS)
    return x,z


def indices(p,g,books,n):
    if p in b.PANELS:return {p:np.arange(n)}
    pos=books[1][2][p71.tag(int(p[-1]),g)]["locations"]
    who=np.asarray(pos)[:,0]
    assert len(who)==n and set(who)==set(range(6))
    return {p+"run"+str(k):np.flatnonzero(who==k)for k in range(6)}


def model(home,i,t):
    return exp.init(home,i,t,True),exp.init(home,i,t,False)


def apply(home,books,i,t,p,g,models):
    start=time.monotonic()
    def read(k):return torch.as_tensor(get(home,books,p,g,k),device=DEV)
    h=read("history")
    pilot=read("pilot")
    n,m=pilot.shape[:2]
    x,y=b.data.gather(h,g)
    slices=[slice(j,j+64)for j in range(0,n,64)]
    act,estimate=zip(*(exp.actions(g,h[j],x[j],y[j],pilot[j],models[0])for j in slices))
    current=torch.cat(act)
    witness=torch.cat(estimate)
    v=torch.cat((pilot[:,:,None].expand(-1,-1,6,-1),read("extra")),-1).contiguous()
    prop,audit=zip(*(exp.read(g,h[j],x[j],y[j],v[j],models[1])for j in slices))
    history,old=reader(home,books,i,t,p,g)
    a=torch.cat((current,torch.as_tensor(history,device=DEV)),1).long()
    z=torch.cat((torch.cat(prop),torch.as_tensor(old,device=DEV)),2)
    assert a.shape==(n*m,len(exp.ACTIONS)) and z.shape==(n*m,6,len(exp.READERS),16)
    assert (a[:,0]==witness[:,:,0].argmin(-1)).all() and torch.isfinite(z).all()
    # Retain new forecasts and choices for further diagnostics on the cluster.
    packet=dict(choice=current.cpu().numpy(),estimate=witness.cpu().numpy(),
                field=torch.cat(prop).cpu().numpy(),audit=torch.cat(audit).cpu().numpy())
    path=home/ROOT/str(i)/(t+b.name(p,g))
    stamp=save(path.with_suffix(".npz"),**packet)
    answer=read("answer").reshape(-1,16)
    lines={}
    for tag,holes in indices(p,g,books,n).items():
        loc=torch.tensor((holes[:,None]*m+np.arange(m)).ravel(),device=DEV)
        ref=answer[loc]
        if not (cost(ref).sum(0)>0.).all():
            raise ValueError("no variation "+tag)
        table0,err=score.reduce(z[loc],ref,a[loc],1,m,len(holes))
        ctx=dict(slot=i,clock=t,panel=tag,gap=g)
        evidence,cal,_,bands=score.diagnostics(ctx,z[loc],ref,a[loc],err,
                                                     torch.cat(audit)[loc],witness[loc])
        # Independently re-evaluate the paired field and policy slices.
        orders=a[loc].cpu().numpy().astype("i8")
        yy=ref.cpu().numpy()
        cols=orders[:,0]
        main=z[loc,a[loc,0]].cpu().numpy()
        allerr=norm2(main-yy[:,None]).sum(0)
        own=norm2(z[loc,:,0].cpu().numpy()-yy[:,None])
        rules=own[np.arange(len(yy))[:,None],orders].sum(0)
        grid=table0["grid"][0].cpu().numpy()
        mass=table0["target"][0].cpu().numpy()
        def delta(v,w):return float(abs((v-w)/mass).max())
        # For the known extreme DropPair failure use a relative tolerance as
        # well. Preserve its absolute error and never drop the model.
        idx=exp.READERS.index("DropPair")
        keep=np.arange(len(exp.READERS))!=idx
        check=max(delta(allerr[keep],grid[keep,0]),delta(rules,grid[0]),
                  delta(norm2(yy).sum(0),mass))
        stress=delta(allerr[idx],grid[idx,0])
        stress_rel=float(np.max(abs(allerr[idx]-grid[idx,0])/np.maximum(mass,allerr[idx])))
        assert max(check,stress_rel)<2.e-9,(tag,check,stress,stress_rel)
        name=t+b.name(tag,g)
        val={k:v[0].cpu().numpy()/mass for k,v in table0.items()if k in ("grid","decision")}
        val["mass"]=mass
        lines[name]=dict(ctx=ctx,n=len(yy),check=check,stress=stress,relative=stress_rel,
            evidence=evidence,cal=cal,bands=bands,stamp=stamp,
            file=save(home/ROOT/str(i)/(name+"_metric.npz"),**val))
    print("complete",i,t,p,g,n*m,round(time.monotonic()-start,2),flush=True)
    return lines


@torch.no_grad()
def run(home,i):
    configure()
    assert torch.cuda.device_count()==1 and "A800"in torch.cuda.get_device_name()
    seal=tr.file(home,tr.ORDER,COMMIT)
    assert seal["slots"][str(i)]["new"]==exp.scores(home,i)[0]
    books=init(home)
    root=home/ROOT/str(i)
    proof={}
    for t in TICKS:
        purge()
        models=model(home,i,t)
        for p,g in PLANS:
            name=t+b.name(p,g)
            f=root/(name+".json")
            if not f.exists():
                with torch.no_grad():data=apply(home,books,i,t,p,g,models)
                ar.put(f,dict(slot=i,commit=COMMIT,old=OLD,piv=PIV,rows=data))
            d=ar.get(f)
            assert (d["commit"],d["old"],d["piv"],d["slot"])==(COMMIT,OLD,PIV,i)
            assert {x["stamp"]for x in d["rows"].values()}=={ar.stamp(f.with_suffix(".npz"))}
            proof[name]=ar.stamp(f)
    ar.put(root/"verified.json",proof)
    print("end",i,flush=True)


def load(home,i):
    root=home/ROOT/str(i)
    proof=ar.get(root/"verified.json")
    assert len(proof)==len(PLANS)*len(TICKS)
    data={}
    for k,sha in proof.items():
        d=b.checked(root/(k+".json"),sha)
        assert (d["commit"],d["old"],d["piv"],d["slot"])==(COMMIT,OLD,PIV,i)
        for j,row in d["rows"].items():
            assert j not in data
            data[j]=row
    assert len(data)==80
    return data


@lru_cache(None)
def registry(view):
    names=stats.names(view)
    idx={k:j for j,k in enumerate(names)}
    refs=stats.subsets(view)
    return names,{k:np.asarray([idx[l]for l in ls])for k,ls in refs.items()}


def summaries(meta,grid,decision):
    for view,y in (("paid",grid[:,:,0]),("decision",decision),("joint",grid.reshape(8,-1,2))):
        names,refs=registry(view)
        xs=y.mean(0)
        assert len(xs)==len(names) and np.isfinite(xs).all()
        for ref,ids in refs.items():
            ctr=ids[np.argmin(xs[ids,0])]
            raw=ids[np.argmin(xs[ids,1])]
            denom=xs[ctr,0]
            yield dict(meta,view=view,reference=ref,center=xs[0,0],rival=names[ctr],
                rival_center=denom,gain=100.*(1.-xs[0,0]/denom),
                strict_wins=int((y[:,0,0]<y[:,ids,0].min(1)).sum()),
                rank=int(1+(xs[refs["Envelope"],0]<xs[0,0]).sum()),
                full=xs[0,1],rival_full=names[raw],raw_min=xs[raw,1],
                ratio=xs[0,1]/xs[raw,1])


def collect(home):
    inputs=[load(home,i)for i in SLOTS]
    dest=home/ROOT/"tables"
    tbl=defaultdict(list)
    piv=defaultdict(list)
    for k in sorted(inputs[0]):
        rec=[data[k]for data in inputs]
        vals=[ar.load(home/ROOT/str(i)/(k+"_metric.npz"),r["file"])for i,r in enumerate(rec)]
        x=rec[0]["ctx"]
        assert all(np.array_equal(v["mass"],vals[0]["mass"])for v in vals)
        for r in rec:
            ctx=r["ctx"]
            for field in ("cal","bands"):tbl[field].extend(r[field])
            tbl["evidence"].append(r["evidence"])
            tbl["checks"].append(dict(ctx,**{z:r[z]for z in ("n","check","stress","relative","file","stamp")}))
        g=np.stack([v["grid"]for v in vals])
        d=np.stack([v["decision"]for v in vals])
        meta={z:x[z]for z in ("clock","gap","panel")}
        tbl["effects"].extend(summaries(meta,g,d))
        if x["panel"].startswith("PIV"):
            piv[x["clock"],x["gap"],x["panel"][:4]].append(np.stack([v[:,0,0]for v in g]))
    assert len(piv)==8 and all(len(a)==6 for a in piv.values())
    # A supplementary average for the six PIV runs for paid spatial risk.
    for (t,g,p),rows in sorted(piv.items()):
        z=np.stack(rows)
        v=z.mean((0,1))
        labels,refs=registry("paid")
        for k,ids in refs.items():
            baseline=z.mean(1)[:,ids].min(1)
            j=ids[v[ids].argmin()]
            tbl["channel"].append(dict(clock=t,gap=g,panel=p,reference=k,
                  center=v[0],per_run=baseline.mean(),gain=100*(1.-v[0]/baseline.mean()),
                  single=labels[j],common=v[j],common_gain=100*(1.-v[0]/v[j]),
                  wins=int((z.mean(1)[:,0]<baseline).sum()),
                  rank=int(1+(v<v[0]).sum())))
    for field,more in (("cal",("coverage","reference")),("evidence",()),("bands",("band",))):
        tbl["mean_"+field]=list(average(tbl[field],("clock","gap","panel")+more))
    assert len(tbl["checks"])==640
    for name,rows in tbl.items():table(dest/(name+".csv"),rows)
    book=dict(h70=OLD,h71=PIV,h72=COMMIT,runs=p71.FILES,
           slots=[ar.stamp(home/ROOT/str(i)/"verified.json")for i in SLOTS])
    ar.put(dest/"proof.json",book)
    print("checks",len(tbl["checks"]),max(r["check"]for r in tbl["checks"]),flush=True)
    archive(home,dest,["proof.json"]+[k+".csv"for k in tbl],"return72_")


if __name__=="__main__":
    root,number,path=sys.argv[1:]
    assert root==ROOT
    if number=="collect":collect(Path(path))
    else:run(Path(path),int(number))
