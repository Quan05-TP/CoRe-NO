"""Read exactly one 27-value pilot and separately priced support. Lock before optional measurements."""
from pathlib import Path
import sys,json
import numpy as np
import torch
from reach53.budget import configure,clock
from .ledger69 import (split,REGISTER,ar,table,save,thefile,ORD,state,receipts,hashlist,tag,
    GAPS,COUNTS,PANELS,STRATEGY,MODEL,SEEDS,TICKS,SLOTS,pilots,units,ANALYTIC,N,NAMES,LEARN,POLICY,edge,layout,plans,HISTORY,gaps,TRAINED)
from .orders import initial,posterior
from .passage import states
from .prospect import optimize
from .subspace63 import Continue
from .layer68 import certificate

from . import support69 as sup, adapt68
from .probe67 import Projection

CHUNK=256


def constructs(g,device):
    return Continue(g,device,multiple=False),[states(g,k,device)for k in range(N)]


@torch.no_grad()
def analytic(q,g,banks,device):
    law,priors=banks
    p=torch.tensor(q,device=device)
    assert p.shape[1]==27
    start=clock(device)
    old=posterior(q,g)
    t0=clock(device)
    choices=optimize(p,priors)[0]
    t1=clock(device)
    d=torch.cat([law.decide(pilot)[0]for pilot in p.split(CHUNK)])
    t2=clock(device)
    result=np.column_stack([old,choices.cpu().numpy(),d.cpu().numpy()])
    assert result.shape==(len(p),len(ANALYTIC)-3)
    return result,dict(variance=t0-start,boundary=t1-t0,diameter=t2-t1)


@torch.no_grad()
def choose(models,prior,x):
    assert x.shape==(len(x),29)
    vals,timing=[],{}
    for k in LEARN:
        net=models[k]
        for _ in range(3):net.scores(x[:CHUNK])
        start=clock(x.device)
        z,q=[torch.cat(y)for y in zip(*(net.scores(b) for b in x.split(CHUNK)))]
        a=z.argmax(1)
        timing[k]=clock(x.device)-start
        assert torch.isfinite(z).all() and torch.isfinite(q).all() and z.shape==(len(x),N)
        vals.append(a)
        if k==POLICY:
            mass=certificate(q,net.book)
            torch.testing.assert_close(z,mass[:,:N]-mass[:,N:2*N],atol=3.e-5,rtol=1.e-5)
            audit=torch.cat((z,mass),1)
    actions=torch.arange(N,device=x.device)[None].expand(len(x),N)
    out=torch.cat((torch.stack(vals,1),actions,prior[x[:,27].long(),None]),1)
    assert audit.size(1)==3*N+2 and torch.isfinite(audit).all()
    return out.cpu().numpy(),audit.cpu().numpy(),timing


@torch.no_grad()
def run(home,dest,slot):
    configure()
    assert torch.cuda.device_count()==1 and "A800" in torch.cuda.get_device_name()
    reg=split(home)
    rows,_=receipts(home,slot)
    d=dest/str(slot)
    start=clock("cuda")
    policies={t:state(home,slot,t)for t in TICKS}
    tinit=clock("cuda")-start
    files={}
    stats=[]
    weights=hashlist(rows)
    proxy={t:sup.network(home,slot,t,weights)for t in TICKS}
    calc=Projection().double().cpu()
    for g in (14,4):
        start=clock("cuda")
        banks=constructs(g,"cuda")
        cost=clock("cuda")-start
        for p in PANELS:
            if g not in gaps(p):continue
            x=pilots(home,p,g,reg)
            q,_=units(x)
            old,analytic_time=analytic(q,g,banks,"cuda")
            public=torch.tensor(initial(q,g),device="cuda")
            calc.geometry(g,edge(p))
            timer=clock("cuda")
            z=torch.cat([calc(b)[:,:,:3]for b in public.cpu().double().split(CHUNK)])
            assert torch.isfinite(z).all()
            plus=z.argmax(1).cpu().numpy()
            projection=clock("cuda")-timer
            base=np.column_stack((old,plus))
            for t in TICKS:
                for net in policies[t][0].values():
                    if callable(getattr(net,"geometry",None)):net.geometry(g,edge(p))
                a,b,timing=choose(*policies[t],public)
                z=np.column_stack((a,base))
                assert z.shape==(COUNTS[p],len(STRATEGY))
                assert (z==z.astype(int)).all() and z.min()>=0 and z.max()<N
                k=t+tag(g,p)
                extra={}
                adapt=0.
                if p in HISTORY:
                    extra,adapt=sup.decisions(home,p,g,slot,t,proxy[t],reg,x,b[:,:N])
                files[k]=save(thefile(d,k),picks=z.astype("u1"),benefit=b,**extra)
                stats.append(dict(slot=slot,clock=t,panel=p,gap=g,n=len(x),setup_all=tinit,
                      setup_banks=cost,projection=projection,exterior=adapt,**analytic_time,**timing))
            print("complete",slot,g,p,len(x),flush=True)
        del banks
    record=dict(slot=slot,split=REGISTER,files=files,weights=weights,support=json.loads(json.dumps(proxy)))
    f=d/"order.json"
    if not f.exists():ar.put(f,dict(record,timing=stats))
    info=ar.get(f)
    assert all(info[k]==v for k,v in record.items())
    print("end",slot,flush=True)


def validate(v,p):
    fields={"picks","benefit"}
    if p in HISTORY:
        fields.update({"exterior","gains","design"})
        assert v["exterior"].shape==(COUNTS[p],len(adapt68.DECISIONS))
        assert v["exterior"].dtype==np.uint8 and v["exterior"].max()<N
        assert v["design"].shape==v["gains"].shape==(COUNTS[p],N)
        assert np.isfinite(v["gains"]).all() and np.isfinite(v["design"]).all()
        np.testing.assert_array_equal(v["design"].argmin(1),v["exterior"][:,0])
    assert set(v)==fields
    z,q=v["picks"],v["benefit"]
    assert z.shape==(COUNTS[p],len(STRATEGY))and z.dtype==np.uint8 and z.max()<N
    assert np.all(z[:,len(LEARN):len(LEARN)+N]==np.arange(N))
    assert q.shape==(len(z),3*N+2) and np.isfinite(q).all()
    assert (q[:,:N].argmax(1)==z[:,0]).all()
    assert (q[:,N:]>=0.).all()and (q[:,N:]<=1.+3.e-5).all()
    np.testing.assert_allclose(q[:,:N],q[:,N:2*N]-q[:,2*N:3*N],atol=3.e-5)


def commit(home):
    reg=split(home)
    orders={}
    stamps=[]
    trials=[]
    timing=[]
    common={}
    proxies=[]
    for slot in SLOTS:
        rows,record=receipts(home,slot)
        stamps.extend(rows)
        trials.extend(record)
        folder=home/ORD/str(slot)
        d=ar.get(folder/"order.json")
        assert d["slot"]==slot and d["split"]==REGISTER and d["weights"]==hashlist(rows)
        assert len(d["files"])==len(d["timing"])==len(GAPS)*len(TICKS)*len(PANELS)
        for t in TICKS:proxies.extend(sup.audit(home,slot,t,d["support"][t]))
        for p in PANELS:
            for g in gaps(p):
                for t in TICKS:
                    k=t+tag(g,p)
                    v=ar.load(thefile(folder,k),d["files"][k])
                    validate(v,p)
                    other=ar.sha(v["picks"][:,-len(ANALYTIC):].tobytes())
                    assert common.setdefault(tag(g,p),other)==other
                    src=next(r for r in record if r["clock"]==t)["source_rule"]
                    assert np.all(v["picks"][:,STRATEGY.index("Source")]==src[(4,8,14).index(g)])
        orders[str(slot)]=d
        timing.extend(d["timing"])
    assert len(stamps)==len(SLOTS)*(len(TRAINED)+2*len(LEARN))==656 and len(trials)==16
    assert len({r["source"]for r in stamps})==2
    assert len({r["regime"] for r in trials})==1
    assert len({r["assignments"]for r in stamps if r["stage"]=="read"})==len(SLOTS)
    hashes={}
    for name,records in (("costs.csv",stamps),("policy.csv",timing),("source.csv",trials),("support.csv",proxies)):
        file=home/ORD/name
        table(file,records)
        hashes[name]=ar.stamp(file)
    path=home/ORD/"locked.json"
    ar.put(path,dict(split=REGISTER,plans=plans(),seeds=SEEDS,orders=orders,tables=hashes,
             model=MODEL,strategy=STRATEGY))
    print("locked",ar.stamp(path),"fits",len(stamps),"orders",len(timing),hashes,flush=True)


if __name__=="__main__":
    job,i,root=sys.argv[1:]
    if job=="lock":commit(Path(root))
    else:
        assert job==ORD
        run(Path(root),Path(job),int(i))
