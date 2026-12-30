"""Independent score and full Helmert-contrast reconstruction of paired totals."""
import sys,time
from pathlib import Path
import numpy as np
import torch
from reach53.budget import configure
from . import manifest73 as d, audit69 as independent,compare73 as c
from .manifest73 import ORDER,FORE,READERS,ACTIONS,FIXED
from .registry import table,ar,save,SLOTS,TICKS
from .reduce import norm,center,cost
from .reduce69 import frac,calibration


def reduce(field,y,a,m):
    n=len(y)//m
    assert len(y)==n*m and a.size()==(n*m,len(ACTIONS))
    assert field.shape==(n*m,6,len(READERS),16)
    e=cost(field-y[:,None,None])
    assert torch.isfinite(e).all()
    u=cost(y)
    torch.testing.assert_close(e[:,:,READERS.index("OldZero")],u[:,None].expand(-1,6,2))
    def block(x):return x.reshape(n,m,*x.shape[1:]).sum(1)
    # One exact error sum per hole in a time quarter. Make the six
    # choices explicit, including the estimates for all deterministic rules.
    parts=[]
    for z in e.split(10,2):
        idx=a[:,:,None,None].expand(-1,-1,z.size(2),2)
        parts.append(block(z.gather(1,idx)).transpose(1,2))
    grid=torch.cat(parts,1)
    f=e[:,:,0]
    rate=torch.nn.functional.one_hot(a[:,0],6).double()
    cond=rate.reshape(n,m,6).mean(1).repeat_interleave(m,0)
    extras=torch.stack((f.mean(1),(f*rate.mean(0)[None,:,None]).sum(1),
                        (f*cond[:,:,None]).sum(1),f.amin(1)),1)
    selected=f.gather(1,a[:,:,None].expand(-1,-1,2))
    decision=block(torch.cat((selected,extras),1))
    torch.testing.assert_close(grid[:,0],decision[:,:len(ACTIONS)])
    torch.testing.assert_close(grid[:,0,FIXED],block(f))
    return dict(target=block(u),frequency=block(rate),grid=grid,fixed=block(f),decision=decision),e


def describe(ctx,field,y,a,err,info,state):
    n=len(y)
    i=torch.arange(n,device=y.device)
    j=a[:,0]
    idx=READERS.index("OldSelfScale")
    frozen=field[i,j,idx]
    result=field[i,j,0]
    loss=err[:,:,0,0]
    z=norm(center(y))
    ref=err[i,j,idx,0]
    ours=loss[i,j]
    e0=center(y-frozen)
    step=center(result-frozen)
    dot=(step*e0).mean(1)
    power=step.square().mean(1)
    alpha=torch.where(power>0,dot/power.clamp_min(1.e-140),0.).clamp(0.,1.)
    best=norm(e0-alpha[:,None]*step)
    assert ((ours-best)>=-1.e-8*(1.+ref)).all()
    def ratio(v):return frac(v.sum(),z.sum())
    lower=loss.amin(1)
    uniform=loss.mean(1)
    same=torch.where(dot>0,ours-best,0.)
    reverse=torch.where(dot<=0,ours-best,0.)
    torch.testing.assert_close(ref-ours,(ref-best)-same-reverse)
    row=dict(ctx,queries=n,mass=float(z.sum()),full_mass=float(norm(y).sum()),informative=int((z>0).sum()),
          center=ratio(ours),anchor=ratio(ref),segment=ratio(best),potential=ratio(ref-best),
          direction=ratio(reverse),overshoot=ratio(same),realized=ratio(ref-ours),
          moves=int((power>0).sum()),positive=int((dot>0.).sum()),
          cosine=float((dot/(norm(step)*norm(e0)).clamp_min(1.e-110)).mean()),
          uniform=ratio(uniform),fixed=frac(loss.sum(0).min(),z.sum()),oracle=ratio(lower),
          captured=frac((uniform-ours).sum(),(uniform-lower).sum()))
    u,v=torch.triu_indices(6,6,offset=1,device=y.device)
    delta=loss[:,u]-loss[:,v]
    for name,num in (("Policy",7),("Experiment",0),("Affine",5),("Known",6)):
        estimate=state[:,u,num]-state[:,v,num]
        good=(delta*estimate>0.).double()+.5*(estimate==0.).double()
        row["pair_"+name]=frac((good*(delta!=0.)).sum(),(delta!=0.).sum())
        row["weighted_"+name]=frac((good*delta.abs()).sum(),delta.abs().sum())
    for p,k in enumerate(d.b.NAMES):row["buy_"+k]=float((j==p).double().mean())
    audit=info[i,j]
    for p,k in enumerate(c.r.CAND):row["weight_"+k]=float(audit[:,p].mean())
    row["strength"]=float(audit[:,c.r.K].mean())
    for k,label in enumerate(("gate","match","hold","log_ratio")):
        row[label]=float(audit[:,c.EVIDENCE+k].mean())
    row["variance_fraction"]=float(audit[:,-3].mean())
    row["ambiguity_fraction"]=float(audit[:,-2].mean())
    cert=audit[:,c.EVIDENCE-4:c.EVIDENCE]
    acc=[]
    bins=[]
    for label,prob,win,target,actual in (("Zero",cert[:,0],ours<z,z,ours),
          ("SelfScale",cert[:,1],ours<ref,ref,ours),
          ("Direction",cert[:,2],dot>0.,ref,ours),
          ("BaseVsZero",cert[:,3],ref<z,z,ref),
          ("NegResidual",-audit[:,-3]-audit[:,-2],ours<z,z,ours)):
        if label=="NegResidual":prob=prob.exp()
        details,tabs=calibration(prob,win,target,actual,z,dict(ctx,reference=label))
        acc.extend(details)
        bins.extend(tabs)
    return row,acc,bins


def packs(home,source,key):
    sealed=d.seal(home,source,FORE,key)
    bought=d.seal(home,source,ORDER,sealed["parent"])
    book=d.raw(home,source,sealed["raw"])
    return book,sealed,bought


def stream(home,source,i,t,k,row,book,seal,order):
    forecasts=d.array(home,source,FORE,i,t,k,seal)
    paid=d.array(home,source,ORDER,i,t,k,order)
    y=d.data(home,book,row,"answer").reshape(-1,16)
    d.validate(forecasts,len(y),FORE)
    d.validate(paid,len(y),ORDER)
    return y,forecasts,paid


@torch.no_grad()
def score(home,source,i,key):
    configure()
    assert torch.cuda.device_count()==1
    book,seal,order=packs(home,source,key)
    folder=d.root(home,source,"reduce")/str(i)
    files={}
    reports=dict(evidence=[],calibration=[],bins=[])
    for t,k,row in d.plans(book):
        values,results,policies=stream(home,source,i,t,k,row,book,seal,order)
        def to(v):return torch.as_tensor(v,device="cuda")
        y=to(values)
        field=to(results["field"])
        a=to(policies["choice"]).long()
        audit,state=to(results["audit"]),to(policies["estimate"])
        del results,policies
        z,e=reduce(field,y,a,len(row["windows"]))
        ctx=dict(slot=i,clock=t,record=row["name"],stride=row["stride"],gap=row["gap"])
        ev,cal,bins=describe(ctx,field,y,a,e,audit,state)
        name=t+"_"+k
        files[name]=save(folder/(name+".npz"),**{k:v.cpu().numpy()for k,v in z.items()})
        del z,e,y,field,a,audit,state
        reports["evidence"].append(ev)
        reports["calibration"].extend(cal)
        reports["bins"].extend(bins)
        print("complete",i,name,len(values),flush=True)
    receipts={}
    for k,rows in reports.items():
        f=folder/(k+".csv")
        table(f,rows)
        receipts[k]=ar.stamp(f)
    ar.put(folder/"proof.json",dict(slot=i,source=source,seal=key,files=files,tables=receipts))


def proof(home,source,i,key):
    folder=d.root(home,source,"reduce")/str(i)
    proof=ar.get(folder/"proof.json")
    assert proof["slot"]==i and proof["seal"]==key and proof["source"]==source
    return folder,proof


def packed(home,source,i,t,k,key):
    folder,p=proof(home,source,i,key)
    name=t+"_"+k
    return ar.load(folder/(name+".npz"),p["files"][name])


def verify(z,ref):
    assert set(z)==set(ref)
    den=ref["target"].sum(0)
    den=np.where(den>0.,den,1.)
    rel=0.
    piece=0.
    whole=0.
    count=0
    worst=""
    for k,x in ref.items():
        v=z[k]
        assert x.shape==v.shape and np.isfinite(v).all()and np.isfinite(x).all()
        if k=="frequency":
            np.testing.assert_array_equal(x,v)
            continue
        err=abs(v-x)/den
        rel=max(rel,float((err/(1.+abs(x)/den)).max()))
        piece=max(piece,float(err.max()))
        if k in ("grid","decision"):
            count+=int(x[0].size//2)
            m=abs((v-x).sum(0))/den
            if m.max()>whole:
                whole=float(m.max())
                w=np.unravel_index(m.argmax(),m.shape)
                worst=(READERS[w[0]]+"+"+ACTIONS[w[1]])if k=="grid"else(ACTIONS+d.EXTRA)[w[0]]
    return dict(points=count,max_unit=piece,max_score=whole,relative=rel,
              absolute_ok=int(max(whole,piece)<independent.TOL),worst=worst)


def audit(home,source,i,key):
    book,seal,order=packs(home,source,key)
    folder=d.root(home,source,"audit")/str(i)
    rows=[]
    for t,k,row in d.plans(book):
        y,results,policies=stream(home,source,i,t,k,row,book,seal,order)
        f=results["field"]
        a=policies["choice"]
        m=len(row["windows"])
        start=np.arange(0,len(y),m)
        ref=independent.direct(lambda j:f[:,j],y,a,start,m,READERS,ACTIONS)
        x=verify(packed(home,source,i,t,k,key),ref)
        rows.append(dict(source=source,clock=t,slot=i,record=row["name"],stride=row["stride"],
                       gap=row["gap"],**x))
        del f,y,results,policies,ref,a
        print("complete",i,k,t,x["absolute_ok"],x["relative"],flush=True)
    table(folder/"checks.csv",rows)
    ar.put(folder/"proof.json",dict(slot=i,seal=key,source=source,checks=ar.stamp(folder/"checks.csv")))


if __name__=="__main__":
    job,i,path,source,phase,key=sys.argv[1:]
    assert phase in ("reduce","audit")
    func=score if phase=="reduce"else audit
    func(Path(path),source,int(i),key)
    print("end",i,flush=True)
