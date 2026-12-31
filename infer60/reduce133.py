"""Score blinded predictions only after verifying the published seal.

Store per-view sufficient statistics on GPFS, export aggregate tables only.
"""
from pathlib import Path
import time,sys,numpy as np
from . import seal132 as lock, reduce108 as legacy
from .registry import ar,save,table

REV="ffadc934bc510f242b8c79d535ae0853b5db024b"
ROOT="reduce133a"
PANELS=lock.spec.LABELS
CLOCKS=lock.d.CLOCKS
LOSS=legacy.LOSS
MAIN=lock.m.MAIN
K=8
MECHANISM=("Q130_OmitLaw","Q130_OmitRead","Decision_GateOff","Change_ReverseTest117",
           "Change_ShiftTest117","Change_StaticTest117")
SELECT=("Full_Current117","Full_BlendTest117","Full_StaticTest117","Full_ReverseTest117",
    "Q130_OmitBoth","Decision_OnlyPrior","Q130_Point","Q130_Diag","Q130_Wide",
    "Change_BlendTest117","Change_LawFlip","Change_LawPacket","Change_LawFrozen",
    "Q130_Even117","Q130_Permuted117","Q130_State117","Q130_Attention117",
    "Q130_H53","Frozen_H53","H106_Observable","Ref_Trace","Ref_AKR","Ref_H53","Zero")
GROUPS=("cluster","run","alt","initial")
T=CLOCKS.index("time")
WATCH=(MAIN,*MECHANISM,*SELECT)
assert len(set(WATCH))==len(WATCH)
BINS=(0.,.0001,.001,.01,.1)
DETAIL=("mean_lower","a","b","shift","actual_size","signal_sq","measured","claimed",
        "weight","moved","fail","worse","reduction","points")


def pools(labels):
    labels=tuple(labels)
    first=labels[:lock.first.READERS]
    eligible=tuple(first[i]for i in legacy.splits(first)["pool"])
    adapted=tuple("Q130_"+k for k in lock.m.tr.SHARED if k!=lock.m.tr.BASE)
    matched=tuple("Q130_"+k for k in lock.m.tr.refs.ARMS)
    fresh=tuple("Full_"+k for k in lock.m.RAW)+("Frozen_H53",)
    primary=eligible+(lock.first.MAIN,)+fresh+adapted
    assert len(primary)==len(set(primary))==542 and MAIN not in primary
    broad=tuple(k for k in labels if k!=MAIN)
    assert len(broad)==616 and len(matched)==6
    assert all(k in labels for k in WATCH)
    return {k:np.array([labels.index(l)for l in v],int)for k,v in
              dict(main=primary,matched=matched,broad=broad,previous=eligible,raw=fresh).items()}


def verified(home,key):
    doc=lock.get(home,key)
    assert doc["revision"]==REV
    pools(doc["readers"])
    return doc


def independent(n):
    c=np.zeros((n,n-1))
    for j in range(1,n):
        c[:j,j-1]=1./np.sqrt(j*(j+1))
        c[j,j-1]=-j*c[0,j-1]
    assert np.allclose(c.T@c,np.eye(n-1))and np.allclose(c.sum(0),0.)
    return c


def columns(home,doc,row):
    short=dict(doc,readers=doc["readers"][:lock.first.READERS])
    tags=tuple(doc["readers"])
    level=lock.first.load(home,doc,row,"linear")["level"][...,lock.c.LEVEL,None,None]
    for k,j,z,_ in legacy.pred(home,short,row):
        clk=CLOCKS[j]
        sample=lock.first.load(home,doc,row,"new",k,clk)
        new=sample["pred"]
        xy=lock.first.load(home,doc,row,"full",k,clk)
        np.testing.assert_array_equal(xy["pred"]+level,new[:,:,:len(lock.m.RAW)])
        np.testing.assert_array_equal(xy["anchor"][:,20:,None]+level,
             new[:,:,len(lock.m.RAW):len(lock.m.RAW)+1])
        np.testing.assert_array_equal(new[:,:,lock.m.NAMES.index("Decision_Zero")],
                                      np.broadcast_to(level[...,0,:],new.shape[:2]+(16,)))
        out=np.concatenate((z,new),2)
        assert out.shape[-2]==len(tags) and out.dtype==np.float64
        yield k,j,out,sample["diagnostic"]


def numerators(z,y,Q):
    # Independent contrast projection and level reconstruction.
    diff=z-y[:,:,None]
    u=legacy.lengths(diff)
    helm=(z.reshape(-1,16)@Q).reshape(*z.shape[:-1],15)
    target=(y.reshape(-1,16)@Q).reshape(*y.shape[:-1],15)
    contrast=np.linalg.norm(helm-target[:,:,None],axis=-1)*.25
    level=np.abs(np.mean(z,-1)-np.mean(y,-1)[:,:,None])
    full=np.hypot(contrast,level)
    other=np.stack((contrast,full,level),axis=2)
    mag=np.abs(z).max(-1)+np.abs(y).max(-1)[:,:,None]
    tol=3.e-12*np.maximum(mag[:,:,None,:],np.finfo(float).tiny)
    gap=np.abs(u-other)
    assert np.isfinite(other).all() and (gap<=tol).all(),float((gap/tol).max())
    return u,float((gap/tol).max())


def diagnostic(y,field,baseline,w):
    # Variables have physical units except for the normalised claim, caps,
    # and dimensionless competence information, which are averaged separately.
    key=lambda n:w[:,:,lock.m.DIAG.index(n)]
    f=legacy.ctr(field)
    b=legacy.ctr(baseline)
    norm=legacy.rms
    h=legacy.ctr(y)
    signal=norm(h)
    ref=norm(b-h)
    err=norm(f-h)
    lower=key("predicted")
    power=key("scale")
    act=key("actual_size")>1.e-5*power
    gain=ref**2-err**2
    claim=lower*power**2
    toler=1.e-8*power**2+1.e-13*np.maximum(err**2,ref**2)
    fail=act&(gain<claim-toler)
    bad=act&(err>ref)
    q=np.stack((lower,key("a"),key("b"),key("drift"),key("actual_size"),
        signal**2,gain,claim,signal,act*signal,fail*signal,bad*signal,ref-err,np.ones_like(signal)),-1)
    assert q.shape[-1]==len(DETAIL)
    codes=np.searchsorted(BINS,lower,side="left")
    assert codes.min()>=0 and codes.max()<=len(BINS)
    sums=np.zeros((len(h),len(BINS)+1,len(DETAIL)))
    for j in range(len(BINS)+1):sums[:,j]=(q*(codes==j)[...,None]).sum(1)
    return sums


def reduce(home,doc,row):
    group,tag,g,n,t,sha=row
    assert group=="public"
    labels=doc["readers"]
    info,y,_=legacy.verify(home,row)
    runs=info["runs"]
    arrays=legacy.clusters(runs)
    arrays["initial"]=np.unique([r["initial"]for r in runs],return_inverse=True)[1].reshape(-1)
    assert all(len(arrays[k])==n for k in GROUPS)
    for k in GROUPS:
        assert all(len(set(arrays[k][arrays["run"]==j]))==1 for j in np.unique(arrays["run"]))
    arrays["ticks"]=np.array([v["ticks"]for v in runs])
    arrays["qnorm"]=legacy.rms(legacy.ctr(y))
    arrays["den"]=legacy.lengths(y[:,:,None]).sum(1)[...,0]
    arrays["num"]=np.empty((n,K,len(CLOCKS),len(LOSS),len(labels)))
    arrays["details"]=np.empty((n,K,len(CLOCKS),len(BINS)+1,len(DETAIL)))
    arrays["time"]=np.empty((n,t,K,len(WATCH)))
    arrays["audit"]=np.zeros((K,len(CLOCKS)))
    Q=independent(16)
    index=[labels.index(k)for k in WATCH]
    seen=set()
    for k,j,z,w in columns(home,doc,row):
        assert (k,j)not in seen
        seen.add((k,j))
        for a in range(0,n,16):
            take=slice(a,a+16)
            u,peak=numerators(z[take],y[take],Q)
            arrays["num"][take,k,j]=u.sum(1)
            arrays["audit"][k,j]=max(arrays["audit"][k,j],peak)
            if j==T:arrays["time"][take,:,k]=np.take(u[:,:,0],index,axis=2)
        arrays["details"][:,k,j]=diagnostic(y,z[:,:,labels.index(MAIN)],
                                  z[:,:,labels.index("Decision_GateOff")],w)
    assert len(seen)==K*len(CLOCKS)
    np.testing.assert_array_equal(arrays["num"][...,labels.index("Zero")],
          np.broadcast_to(arrays["den"][:,None,None],arrays["num"].shape[:-1]))
    np.testing.assert_array_equal(arrays["num"][...,labels.index(lock.first.MAIN)],
                                  arrays["num"][...,labels.index(lock.first.DUPLICATE)])
    assert np.all(arrays["details"][...,DETAIL.index("points")].sum(-1)==t)
    return arrays


def run(root,home,key,i,n):
    doc=verified(home,key)
    assert root.name==ROOT
    start=time.monotonic()
    for j,row in enumerate(sorted(lock.d.plans(home),key=lambda v:-v[3]*v[4])):
        if j%n!=i:continue
        tag=row[1]
        f=root/(tag+".npz")
        if f.with_suffix(".json").exists():
            legacy.item(root,tag,key)
            continue
        a=reduce(home,doc,row)
        sha=save(f,**a)
        ar.put(f.with_suffix(".json"),dict(tag=tag,seal=key,sha=sha))
        print("verified",tag,len(a["den"]),float(a["audit"].max()),
              round(time.monotonic()-start,2),flush=True)
    print("end",i,flush=True)


if __name__=="__main__":
    dest,path,key,i,n=sys.argv[1:]
    run(Path(dest),Path(path),key,int(i),int(n))
