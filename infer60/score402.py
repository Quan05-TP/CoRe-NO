"""Open held measurements only after a full hashed ledger has been published."""
from pathlib import Path
import numpy as np,torch
import csv,math,time,sys
from . import acquire386 as a,array387 as v,freeze401 as f,learn400 as m
from .registry import ar,table,save
from .report69 import archive
ROOT="score402a"
LOCK="7f1ca3f315df97e2e6925afba97fe142bdb660c018e0ed4bbc2ab65279504d8b"
FIDS=(*v.KEYS,"centerTime","outerTime","tailTime")
def device(x):return torch.as_tensor(x,device="cuda")
class DAS:
    def __init__(self,d,tau,sites):
        t=device(tau[:,sites])
        lo=t.long()
        self.alpha=t-lo
        self.ids=lo+v.Q*torch.arange(len(sites),device=t.device)
        self.scale=1./d.n
        self.bins=device(v.USED)
        self.f=1j*device(v.F)/1.e6
    def apply(self,series):
        x=torch.zeros((*series.shape[:-1],v.Q//2+1),device=series.device,dtype=torch.complex128)
        x[...,self.bins]=series*self.f
        y=torch.fft.irfft(x,n=v.Q,dim=-1)
        z=y.flatten(-2)
        return ((1.-self.alpha)*z[...,self.ids]+self.alpha*z[...,self.ids+1]).sum(-1)*self.scale
def compute(d,z,y,pred,tr,te,tau):
    back=DAS(d,tau,te)
    gt=device(y)
    boundary=back.apply(gt)
    full=boundary+DAS(d,tau,tr).apply(device(z))
    def eu(x):
        return x.flatten(-2).norm(dim=-1)
    freq=device(v.F)
    bands=(freq<1.5e6,(freq>=1.5e6)&(freq<3.e6),freq>=3.e6)
    den=[eu(gt[...,mask]) for mask in bands]
    times=np.arange(v.Q)
    delta=abs(times-round(d.radius.mean()*a.FS/d.c-v.SAMPLES[0]))
    windows=[device(x) for x in (delta<278,(delta>=278)&(delta<521),delta>=521)]
    def trace(q):
        x=torch.zeros((*q.shape[:-1],v.Q//2+1),device=q.device,dtype=torch.complex128)
        x[...,back.bins]=q
        return torch.fft.irfft(x,n=v.Q,dim=-1)
    clean=trace(gt)
    win=[eu(clean[...,mask])for mask in windows]
    parts=[]
    for s in range(0,len(pred),4):
        err=device(pred[s:s+4])-gt
        r=back.apply(err).norm(dim=-1)
        values=[eu(err)/eu(gt),r/boundary.norm(dim=-1),r/full.norm(dim=-1)]
        values+=[eu(err[...,mask])/d0 for mask,d0 in zip(bands,den)]
        x=trace(err)
        values+=[eu(x[...,mask])/d0 for mask,d0 in zip(windows,win)]
        parts.append(torch.stack(values,-1).cpu().numpy())
    a0=np.concatenate(parts)
    assert np.isfinite(a0).all()and a0.shape==(len(f.NAMES),5,len(FIDS))
    return a0
def run(root,home,i):
    p=home/f.ROOT/"sealed.json"
    assert ar.stamp(p)==LOCK
    ledger=ar.get(p)
    assert ledger["primary"]==f.PRIMARY and ledger["methods"]==list(f.NAMES)
    assert ar.stamp(p.parent/"ledger.csv")==ledger["ledger"]
    t=time.monotonic()
    rows=[];checks=[];group=[];probe=[]
    for j in range(2):
        d=v.measured(home,j);tau=v.cart(d,80)
        for k in range(i,48,8):
            file=p.parent/f"d{j}i{k}.npz"
            assert ar.stamp(file)==ledger["predictions"][j*48+k]
            obj=d.ids[6+k//2]
            kind=a.MASKS[k%2]
            tr,te=a.mask(d.n,kind)
            with np.load(file,allow_pickle=False)as g:
                assert np.array_equal(g["tr"],tr)and np.array_equal(g["te"],te)
                assert np.allclose(g["features"],m.paths(d,tr,te),atol=1.e-10,rtol=0.)
                x=g["est"]
            assert x.shape==(len(f.NAMES),5,len(te),len(v.F))
            z=v.preprocess(d.observed(obj,kind))
            y=v.preprocess(np.stack([d.trace(obj,w,te)[0]for w in a.WL]))
            if kind=="sparse":groups={"sparse":np.ones(len(te),bool)}
            else:
                hole=(te>=3*d.n//8)&(te<5*d.n//8)
                groups={"gap":np.ones(len(te),bool),"hole":hole,"outer":~hole}
            for label,ix in groups.items():
                # Field denominator for hole/outer is for that measured sector plus the common input sites.
                scores=compute(d,z,y[:,ix],x[:,:,ix],tr,te[ix],tau)
                for method,s in zip(f.NAMES,scores):
                    rows.append(dict(device=j,subject=obj,layout=label,method=method,**dict(zip(FIDS,s.mean(0)))))
                    if method in (f.PRIMARY,"Proper","Blend","PatchIncrement","MaskNet","Local"):
                        for wl,tbl in zip(a.WL,s):
                            probe.append(dict(device=j,subject=obj,layout=label,method=method,wl=wl,wave=tbl[0],central=tbl[1]))
                if k<8:
                    ind=f.NAMES.index(f.PRIMARY)
                    other=(j*17+k*7+2)%len(f.NAMES)
                    sample={f.NAMES[b]:x[b][:,ix].astype(complex)for b in (ind,other)}
                    independent=v.metrics(d,z,y[:,ix],sample,tr,te[ix],tau)
                    for key,true in independent.items():
                        gap=np.max(abs(true-scores[f.NAMES.index(key),:,:len(v.KEYS)]))
                        assert gap<1.e-8,(j,k,label,key,gap)
                        checks.append(dict(device=j,k=k,layout=label,method=key,maxdiff=gap))
            features=m.paths(d,tr,te)
            for tag,take in (("near",features[0]<2.),("remote",features[0]>=2.),
                    ("far_supported",(features[0]>=2.)&(features[1]<=8.)),
                    ("far_shadow",(features[0]>=2.)&(features[1]>8.))):
                if not take.any():continue
                for method in (f.PRIMARY,"Nearby","Proper","PatchBlend","PatchIncrement","WithoutOpposite","MaskNet","Shadow","Phase"):
                    err=x[f.NAMES.index(method)][:,take]-y[:,take]
                    group.append(dict(device=j,subject=obj,layout=kind,sector=tag,method=method,
                         count=int(take.sum()),wave=v.relative(err,y[:,take]).mean()))
            print("scored",j,k,round(time.monotonic()-t,2),flush=True)
    ar.put(root/f"r{i}.json",dict(rows=rows,checks=checks,group=group,probe=probe))
    print("end",i,flush=True)

def summary(root,home):
    files=[]
    def store(name,seq):
        assert seq
        table(root/name,seq)
        files.append(name)
    read=[ar.get(root/f"r{i}.json")for i in range(8)]
    for name,file in (("checks","validation.csv"),("group","sectors.csv"),("probe","colors.csv")):
        seq=[r for obj in read for r in obj[name]]
        store(file,seq)
        if name=="checks":print("audit",len(seq),max(r["maxdiff"] for r in seq))
    rows=[r for obj in read for r in obj["rows"]]
    sub=sorted({r["subject"]for r in rows})
    labels=("sparse","gap","hole","outer")
    assert len(sub)==24
    shape=(len(sub),2,4,len(f.NAMES),len(FIDS))
    X=np.full(shape,np.nan)
    assert len(rows)==np.prod(shape[:-1])
    for r in rows:
        X[sub.index(r["subject"]),r["device"],labels.index(r["layout"]),f.NAMES.index(r["method"])]=[r[k] for k in FIDS]
    assert np.isfinite(X).all()
    store("objects.csv",rows)
    cases=[("overall",X[:,:,:2].mean((1,2)))]
    for j in range(2):
        cases.append((a.DEVICE[j],X[:,j,:2].mean(1)))
        for k,key in enumerate(labels):cases.append((a.DEVICE[j]+"_"+key,X[:,j,k]))
    for k,key in enumerate(labels):cases.append((key,X[:,:,k].mean(1)))
    rng=np.random.default_rng(732744)
    num=10000
    codes=np.array([a.serial(s)for s in sub])
    ids=np.unique(codes)
    assert len(ids)==20
    def raw(n):return rng.multinomial(n,np.ones(n)/n,size=num)/float(n)
    Q=np.stack([(codes==v)/np.sum(codes==v)for v in ids])
    plans=[("phantom",raw(24),np.eye(24)),("group",raw(20),Q)]
    summary=[];paired=[];chosen=[];best_by_cell=[]
    ix=f.NAMES.index(f.PRIMARY)
    rivals=[j for j,meth in enumerate(f.NAMES) if j!=ix]
    tiers=dict(all=rivals,reference=[f.NAMES.index(k)for k in (*f.STANDARD,*f.NEURAL,"Center","Nearby","Proper","Phase","Motion","Local","Simple","TwoStage")],
               neural=[f.NAMES.index(k)for k in f.NEURAL],common=[f.NAMES.index(k)for k in (*f.HEAVY,*f.ROUTES)if k!=f.PRIMARY],
               adaptive=[f.NAMES.index(k)for k in ("CV","Blend","Stack","Adapt","PatchCV","PatchBlend","PatchStack","PatchAdapt","MixOnly","StackOnly")])
    def contrast(tag,metric,group,tier,fixed,a0,b0,delta,M,e):
        lo,hi=np.quantile(delta,[.025,.975])
        return dict(condition=tag,metric=metric,sample=group,control=tier,fixed=fixed,
              primary=a0,ref=b0,pct=100.*(1-a0/b0),drop=b0-a0,lo=lo,hi=hi,sim=np.quantile(delta,.05/8),
              positive=np.mean(delta>0),wins=int(np.sum(M)),n=len(M),rank=e)
    for name,Y in cases:
        base=Y.mean(0)
        for j,k in enumerate(f.NAMES):
            summary.append(dict(condition=name,method=k,**dict(zip(FIDS,base[j]))))
        for axis,key in enumerate(FIDS):
            for group,draws,G in plans:
                B=G@Y[:,:,axis]
                means=B.mean(0)
                Z=draws@B
                a0=means[ix]
                e=int(1+(means<means[ix]).sum())
                for tier,cols in tiers.items():
                    ref=cols[np.argmin(means[cols])]
                    delta=Z[:,cols].min(1)-Z[:,ix]
                    r=contrast(name,key,group,tier,f.NAMES[ref],a0,means[ref],delta,B[:,ref]>B[:,ix],e)
                    chosen.append(r)
                    if group=="phantom" and key in ("wave","central") and tier=="all" and (name=="overall" or "_"in name and name.split("_")[-1]!="outer"):
                        print(name,key,r["fixed"],*[round(float(r[p]),5)for p in ("primary","ref","lo","hi")],e)
                if key in ("wave","central","full"):
                    for col in rivals:
                        paired.append(contrast(name,key,group,f.NAMES[col],f.NAMES[col],a0,means[col],Z[:,col]-Z[:,ix],B[:,col]>B[:,ix],e))
    # Privilege each layout and instrument with its own comparator. Same object draws throughout.
    for axis,key in enumerate(FIDS[:3]):
        for group,draws,G in plans:
            z=X[:,:,:2,:,axis].reshape(len(sub),4,-1)
            scores=(G@z.reshape(24,-1)).reshape(len(G),4,-1)
            mu=scores.mean(0)
            ids=[rivals[v] for v in mu[:,rivals].argmin(1)]
            per=np.stack([scores[:,c,id]for c,id in enumerate(ids)],1).mean(1)
            primary=scores[:,:,ix].mean(1)
            D=(draws@scores.reshape(len(G),-1)).reshape(num,4,-1)
            delta=D[:,:,rivals].min(2).mean(1)-D[:,:,ix].mean(1)
            best_by_cell.append(contrast("per_cell",key,group,"all","/".join(f.NAMES[v]for v in ids),
                             primary.mean(),per.mean(),delta,per>primary,0))
    store("means.csv",summary)
    store("paired.csv",paired)
    store("contrast.csv",chosen)
    store("per_cell.csv",best_by_cell)
    p=home/f.ROOT/"ledger.csv"
    assert ar.stamp(p)==ar.get(p.parent/"sealed.json")["ledger"]
    cost=[]
    with p.open()as rd:ledger=list(csv.DictReader(rd))
    for d in ("0","1","both"):
        t=[r for r in ledger if d=="both" or r["device"]==d]
        for key in ("io","initial","standard","lag","common","bank","neighbor","folds","decide","route","neural","early","total",*["extra_"+k for k in ("prepare",*f.ROUTES)]):
            b=np.array([float(r[key])for r in t])
            cost.append(dict(device=d,component=key,mean=b.mean(),median=np.median(b),p95=np.quantile(b,.95),n=len(t)))
    store("times.csv",cost)
    ar.put(root/"sealed.json",dict(source=LOCK,sha256={file:ar.stamp(root/file)for file in files}))
    print("locked",ar.stamp(root/"sealed.json"))
    archive(home,root,[*files,"sealed.json"],"pack402_")
if __name__=="__main__":
    root,home,job=Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3]
    assert root.name==ROOT
    if job=="summary":summary(root,home)
    else:run(root,home,int(job))
