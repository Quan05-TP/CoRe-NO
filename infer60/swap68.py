"""Controlled policy swaps and the price of reusing exterior records.

Post-release analysis for H67. Additional pre-release specification for H68.
Consume sealed choices and predictions with no parameter updates. Results
never enter a policy. Writes aggregate diagnostics only.
"""
import numpy as np
from pathlib import Path
from collections import defaultdict
import sys,zipfile,io
from . import ledger67,ledger68,reduce67,reduce68,adapt67,adapt68,forecast67,forecast68
from .registry import ar,table

PRIOR="947bc9b1bcfcbde47de4bce7b603e9327635ffb1d733994b757b345c0755656a"


def rms(v):
    return np.linalg.norm(v-v.mean(-1,keepdims=True),axis=-1)/4.


def center(v):
    return v-v.mean(-1,keepdims=True)


def safe_ratio(a,b):
    return float(a/b)if b>0. else ""


def stratify(z):
    # Report actual mass even in a block with zero target magnitude.
    cut=np.quantile(z,[.2,.4,.6,.8])
    return np.searchsorted(cut,z)


def preflight(which,key):
    if which=="H67":
        assert key==PRIOR
        return ledger67,reduce67,adapt67,forecast67
    assert which=="H68"
    return ledger68,reduce68,adapt68,forecast68


def policy_metrics(y,v,buy):
    """Conditional value relative to globally or locally matched selection."""
    assert v.shape==(len(y),6,16) and len(buy)==len(y)
    errors=rms(v-y[:,None])
    ev=errors[np.arange(len(y)),buy]
    return errors,ev


def best_mix(y,base,change):
    """Oracle step in [0,1] and signed unrestricted ray for diagnostics."""
    a=center(y-base)
    d=center(change)
    b=np.sum(d*d,axis=1)
    t=np.divide((a*d).sum(1),b,where=b>0.,out=np.zeros_like(b))
    e=rms(a-t[:,None]*d)
    h=rms(a-np.clip(t,0.,1.)[:,None]*d)
    assert (h+1.e-10+1.e-9*e>=e).all()
    return e,h


def swap(v,y,z,pack,hist,frames):
    """v: packet reader. z: same reader plus history. Two frozen selectors."""
    n=len(y)
    assert v.shape==z.shape==(n,6,16)
    assert n%frames==0 and pack.shape==hist.shape==(n,)
    assert np.all((hist>=0)&(hist<6)&(pack>=0)&(pack<6))
    j=np.arange(n)
    den=rms(y)
    total=den.sum()
    assert total>0.
    a,b=policy_metrics(y,v,pack)
    c,d=policy_metrics(y,z,hist)
    u=a[j,hist]
    w=c[j,pack]
    on_old=b-w
    on_new=u-d
    fixed_policy=b-u
    changed_policy=w-d
    read=.5*(on_old+on_new)
    policy=.5*(fixed_policy+changed_policy)
    scale=max(1.,float(max(v.max(),z.max(),den.max(),-v.min(),-z.min())))
    np.testing.assert_allclose(read+policy,b-d,atol=1.e-12*scale)
    np.testing.assert_allclose(on_new-on_old,changed_policy-fixed_policy,atol=1.e-12*scale)
    def local(choices,errors):
        act=np.eye(6)[choices]
        def ref(k):
            f=act.reshape(-1,k,6).mean(1,keepdims=True)
            return np.sum(f*errors.reshape(-1,k,6),axis=2).reshape(-1)
        return ref(n),ref(frames)
    pg,pl=local(pack,a)
    hg,hl=local(hist,c)
    mean=lambda x:float(x.sum()/total)
    def match(g,l,s):
        return mean(g-l),mean(l-s)
    pcontext,ptarget=match(pg,pl,b)
    hcontext,htarget=match(hg,hl,d)
    prior=v[j,hist]
    update=z[j,hist]-prior
    ray,segment=best_mix(y,prior,update)
    # A change projects onto the true error and may also create transverse loss.
    err=center(y-prior)
    dot=(err*center(update)).mean(1)
    reduction=2.*dot-rms(update)**2
    np.testing.assert_allclose(reduction,(u-d)*(u+d),atol=1.e-12*scale*scale,rtol=1.e-7)
    useful=(on_new>0.)
    evidence=np.stack((b,u,w,d,den,on_old,on_new,read,policy,u-segment,
                       np.maximum(0.,on_new),np.maximum(0.,-on_new)),axis=1)
    gap=np.where(rms(update)>0.,np.sign(dot),0.)
    return dict(packet=mean(b),packet_new=mean(u),history_old=mean(w),history=mean(d),
         reader_old=mean(on_old),reader_new=mean(on_new),decision_packet=mean(fixed_policy),
         decision_history=mean(changed_policy),reader_contribution=mean(read),policy_contribution=mean(policy),
         interaction=mean(on_new-on_old),net=mean(b-d),changed=float((pack!=hist).mean()),
         positive=mean(on_new.clip(min=0.)),negative=mean((-on_new).clip(min=0.)),
         packet_context=pcontext,packet_pilot=ptarget,history_context=hcontext,history_pilot=htarget,
         packet_uniform=mean(a.mean(1)),history_uniform=mean(c.mean(1)),
         packet_best_layout=mean(a.min(1)),history_best_layout=mean(c.min(1)),
         packet_matched=mean(pg),packet_local=mean(pl),history_matched=mean(hg),history_local=mean(hl),
         oracle_binary=mean(np.minimum(u,d)),oracle_segment=mean(segment),oracle_ray=mean(ray),
         step_cost=mean(d-segment),extrapolation_gain=mean(segment-ray),residual_on_line=mean(ray),
         wrong_sign_harm=mean((-on_new).clip(min=0.)*(dot<=0.)),
         overshoot_harm=mean((-on_new).clip(min=0.)*(dot>0.)),
         anchor_mass=mean(rms(prior)),movement_mass=mean(rms(update)),
         aligned_rate=float((gap>0.).mean()),better_rate=float(useful.mean()),n=n,den=float(total)),evidence


def strata(ctx,evidence,fields):
    """All columns summed, including empty bins, to preserve zero-mass cases."""
    names=("packet","packet_new","history_old","history","truth","reader_old","reader_new",
           "reader","policy","available_motion","positive","negative")
    assert evidence.shape[1]==len(names)
    for key,feature in fields.items():
        assert feature.shape==(len(evidence),) and np.isfinite(feature).all()
        q=stratify(feature)
        for i in range(5):
            ix=q==i
            record=dict(zip(names,evidence[ix].sum(0)))
            yield dict(**ctx,feature=key,group=i,count=int(ix.sum()),feature_sum=float(feature[ix].sum()),**record)


def assess(home,which,key,slot):
    led,red,op,fore=preflight(which,key)
    doc,lock=led.sealed(home,key)
    reg=led.split(home)
    out=[]
    bins=[]
    for p in led.HISTORY:
        time=len(led.GRID[p][2])
        for g in led.GAPS:
            y=red.labels(home,reg,p,g)
            for tick in led.TICKS:
                ctx=dict(study=which,slot=slot,clock=tick,panel=p,gap=g)
                pick=led.pick(home,lock,slot,tick,g,p)
                hi,pa=pick["exterior"][:,0],pick["picks"][:,0]
                v,aux=fore.extended(home,p,g,slot,tick,doc)
                reader=v[:,:,op.METHODS.index("NoHistory")]
                update=v[:,:,op.METHODS.index(op.PRIMARY)]
                record,cost=swap(reader,y,update,pa,hi,time)
                # The sums across policies must equal the public score files
                # in all four counterfactual cells, in original units.
                right=red.load(home,slot,tick,g,p,key,red.PAST)
                left=red.load(home,slot,tick,g,p,key,red.PACK)
                base=red.books(red.PAST)[0].index("NoHistory")
                prior=red.books(red.PAST)[1].index(led.POLICY)
                summary=right["grid"].sum(0)[:,:,0]/right["target"].sum(0)[0]
                for i,j,label in ((base,prior,"packet"),(0,prior,"history_old"),
                                    (base,0,"packet_new"),(0,0,"history")):
                    np.testing.assert_allclose(record[label],summary[i,j],rtol=2.e-9,atol=2.e-10)
                np.testing.assert_allclose(record["packet"],left["grid"][:,0,0,0].sum()/
                                           left["target"][:,0].sum(),rtol=2.e-9,atol=2.e-10)
                out.append(dict(**ctx,**record))
                row=np.arange(len(y))
                fields={k:aux[row,hi,i]for i,k in enumerate(red.EXT_FIELDS)}
                fields.update(history_forecast=pick["gains"][row,hi],
                              packet_forecast=pick["benefit"][row,pa],
                              selection_margin=np.diff(np.sort(pick["design"],axis=1)[:,:2],axis=1)[:,0])
                bins.extend(strata(ctx,cost,fields))
                print("swap",which,slot,tick,p,g,round(record["net"],7),flush=True)
                del v,aux,reader,update
    assert len(out)==4*len(led.HISTORY)
    root=home/("counter"+which[1:]+"a")/str(slot)
    files={}
    for name,rows in (("paired",out),("bins",bins)):
        f=root/(name+".csv")
        table(f,rows)
        files[name]=ar.stamp(f)
    ar.put(root/"proof.json",dict(slot=slot,study=which,seal=key,files=files))
    print("end",slot,flush=True)


def collect(home,which,key):
    from .report import read
    from .report68 import average
    led,red,op,fore=preflight(which,key)
    led.sealed(home,key)
    folder=home/("counter"+which[1:]+"a")
    data=defaultdict(list)
    for i in range(8):
        f=folder/str(i)
        info=ar.get(f/"proof.json")
        assert (i,which,key)==(info["slot"],info["study"],info["seal"])
        for k,h in info["files"].items():data[k].extend(read(f/(k+".csv"),h))
    hashes={}
    for name,items in data.items():
        file=folder/(name+".csv")
        table(file,items)
        hashes[file.name]=ar.stamp(file)
        if name=="paired":plus=()
        else:plus=("feature","group")
        rows=list(average(items,("study","gap","panel","clock",*plus)))
        f=folder/(name+"_summary.csv")
        table(f,rows)
        hashes[f.name]=ar.stamp(f)
        if name=="paired":
            for row in rows:
                if row["gap"]=="14":
                    print(row["panel"],row["clock"],*(round(float(row[k]),6)for k in
                       ("net","reader_contribution","policy_contribution","history_context",
                        "history_pilot","wrong_sign_harm","overshoot_harm","oracle_segment")),flush=True)
    ar.put(folder/"manifest.json",dict(sha256=hashes))
    buf=io.BytesIO()
    with zipfile.ZipFile(buf,"w")as z:
        for name in sorted((*hashes,"manifest.json")):
            z.writestr(zipfile.ZipInfo(name),(folder/name).read_bytes(),compress_type=zipfile.ZIP_DEFLATED)
    h=ar.sha(buf.getvalue())
    dest=home/("swaps"+which[1:]+"_"+h[:12]+".zip")
    ar.write(dest,buf.getvalue())
    print("stored",dest.name,h,len(buf.getvalue()),flush=True)


def verify():
    rng=np.random.default_rng(68473)
    n,f=98,7
    x=rng.normal(size=(n,6,16))
    y=rng.normal(size=(n,16))
    z=rng.normal(size=x.shape)
    p,q=rng.integers(6,size=(2,n))
    y[:4]=0.
    v,e=swap(x,y,z,p,q,f)
    np.testing.assert_allclose(v["reader_contribution"]+v["policy_contribution"],v["net"])
    np.testing.assert_allclose(v["wrong_sign_harm"]+v["overshoot_harm"],v["negative"])
    np.testing.assert_allclose(v["history_context"]+v["history_pilot"],v["history_matched"]-v["history"])
    u,_=swap(x,y,x,p,q,f)
    np.testing.assert_allclose(u["reader_contribution"],0.)
    np.testing.assert_allclose(u["policy_contribution"],u["net"])
    a,_=swap(x,y,z,p,p,f)
    np.testing.assert_allclose(a["policy_contribution"],0.)
    assert v["oracle_ray"]<=v["oracle_segment"]<=v["oracle_binary"]<=min(v["history"],v["packet_new"])
    fixed=rng.integers(6,size=n//f).repeat(f)
    b,_=swap(x,y,z,fixed,fixed,f)
    np.testing.assert_allclose([b["history_pilot"],b["packet_pilot"]],0.,atol=1.e-13)
    print("swap identities verified",flush=True)


if __name__=="__main__":
    verify()
    if len(sys.argv)>1:
        root,study,key,slot=sys.argv[1:]
        if slot=="collect":collect(Path(root),study,key)
        else:assess(Path(root),study,key,int(slot))
