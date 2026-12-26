"""Post-commit server reducer. NumPy only. No raw reports in the result.

The first array preserves sums for every seed and method of every whole
sampling unit. The diagnostic arrays retain the complete design family,
policy regret, confidence and spatial/temporal performance strata.
"""
from pathlib import Path
import json,time
import numpy as np
from . import records as R,protocol as A,custody as C

REPLAYS=tuple(k+".Replay"for k in A.REPLAY)
ALL=A.METHODS+REPLAYS
POS={k:i for i,k in enumerate(ALL)}
POOLS={**A.POOLS,"same":REPLAYS+tuple(A.PRIMARY+"."+k for k in A.DECODERS),"hold":("Hold",)}
P=len(A.PANELS)
H=len(ALL)
V=len(A.FEATURED)
G=sum(A.GROUPS)
F=A.REGULAR.index("0")
BINS=10
QUOTAS=(.1,.25,.5,.75,1.)
HOLD=POS["Hold"]
MAIN=POS[A.NOMINEE]
SHAPE=(len(A.CLOCKS),len(A.SEEDS))
METER=("n","wins","prediction","brier","logLoss","error","hold","confidenceGain","auc")
POLICY=("0","1","2","3","hits","best","regret","secondRegret","firstBound",
        "openChange","openCost","staticChange","staticCost","slopeCost","uniformCost",
        "chosenTime","chosenSpace","secondSwitch","positiveFollow","positiveSwitch",
        "correctSecond","benefit","opportunity")
CUT=("count","error","hold","wins","prediction")
DIM={"cluster":SHAPE+(H,G),"slice":SHAPE+(H,None),
     "policy":SHAPE+(V,P,len(POLICY)),
     "calibration":SHAPE+(V,P,len(METER)),
     "bins":SHAPE+(V,P,BINS,len(CUT)),
     "retained":SHAPE+(V,P,len(QUOTAS),len(CUT))}
assert H==len(A.METHODS)+len(A.REPLAY) and len(POS)==H and F==6


def schema():
    return dict(protocol=R.pin(A.manifest()),methods=ALL,pools=POOLS,
                meter=METER,policy=POLICY,columns=CUT,arrays=DIM,quotas=QUOTAS,bins=BINS)


def digest():
    return R.pin(schema())


def rms(a):
    a=np.asarray(a,dtype=np.float64)
    return np.sqrt(np.mean(a*a,axis=-1))


def auc(win,q):
    # Rank test with ties. If the target is constant the value is undefined.
    n=int(win.sum())
    if n==0 or n==len(win):return -1.
    u,ix,cnt=np.unique(q,return_inverse=True,return_counts=True)
    rank=np.cumsum(cnt)-(cnt-1)*.5
    return (rank[ix[win]].sum()-n*(n+1)*.5)/(n*(len(win)-n))


def confidence(err,hold,v):
    logit,margin=np.asarray(v,float).T
    p=1./(1.+np.exp(-np.clip(logit,-700.,700.)))
    win=err<hold
    brier=np.mean((p-win)**2)
    logloss=np.logaddexp(0.,np.where(win,-logit,logit)).mean()
    meter=[len(p),win.sum(),p.mean(),brier,logloss,err.mean(),hold.mean(),
           margin.mean(),auc(win,p)]
    loc=np.minimum((BINS*p).astype(int),BINS-1)
    totals=np.column_stack([np.ones(len(p)),err,hold,win,p])
    bins=np.stack([np.bincount(loc,v,minlength=BINS)for v in totals.T],1)
    # Deterministic tie resolution in the precommitted shuffled order.
    order=np.argsort(-p,kind="stable")
    c=np.cumsum(totals[order],0)
    keep=c[np.ceil(np.asarray(QUOTAS)*len(p)).astype(int)-1]
    return np.asarray(meter),bins,keep


def regret(err,layout):
    # Each forced path includes the measurements the policy did not request.
    # Only the path that it actually requested is a deployable choice.
    pos=A.REGULAR.index
    a=layout[pos("Learned")].astype(int)
    e=err[pos("Learned")]
    x=err[F:F+4]
    k=np.arange(len(a))
    own=x[a,k]
    first=a//2
    better=x[a^1,k]
    second=np.minimum(own,better)
    oracle=x.min(0)
    oc=layout[pos("Open")].astype(int)
    stat=layout[pos("Static")].astype(int)
    assert (oc//2==first).all()
    def mean(name):return err[pos(name)].mean()
    change=oc!=a
    out=[*np.bincount(a,minlength=4),(own==oracle).sum(),oracle.mean(),
         (own-oracle).mean(),(own-second).mean(),(second-oracle).mean(),
         change.sum(),mean("Open"),(stat!=a).sum(),mean("Static"),mean("Slope"),
         mean("Uniform"),(first==0).sum(),(first==1).sum(),(a%2==1).sum(),
         ((own<better)&(a%2==0)).sum(),((own<better)&(a%2==1)).sum(),
         (own<=better).sum(),(err[pos("Open")]-e).mean(),(better-own).mean()]
    assert len(out)==len(POLICY)
    return out


class Index:
    def __init__(self,m):
        assert m.shape==(A.RECORDS,4)
        p,g,t,z=m.T
        self.panels=[np.flatnonzero(p==j)for j in range(P)]
        self.starts=np.r_[0,np.cumsum(A.GROUPS)]
        self.cluster=self.starts[p]+g
        self.count=np.bincount(self.cluster,minlength=G)
        assert len(self.count)==G and self.count.min()>0
        assert [len(j)for j in self.panels]==list(A.SIZES)
        for j,ids in enumerate(self.panels):
            assert np.array_equal(np.unique(g[ids]),np.arange(A.GROUPS[j]))
        # Parameters with more replicates contribute more windows.
        # Bootstrap entire parameters, retaining each one's multiplicity.
        self.strata,self.slice=np.unique(m[:,[0,2,3]],axis=0,return_inverse=True)
        self.slice=self.slice.reshape(-1)
        self.n=len(self.strata)
        self.tally=np.bincount(self.slice,minlength=self.n)
        self.meta=dict(count=self.count.tolist(),strata=self.strata.tolist(),tally=self.tally.tolist())
        self.dims=dict(DIM,slice=SHAPE+(H,self.n))

    def reduce(self,e):
        assert e.shape==(A.RECORDS,)and np.isfinite(e).all()and e.min()>=0.
        return (np.bincount(self.cluster,weights=e,minlength=G),
                np.bincount(self.slice,weights=e,minlength=self.n))


class Tables:
    def __init__(self,m,y):
        self.index=Index(m)
        self.y=y.astype(np.float64)
        assert self.y.shape==(A.RECORDS,16)and np.isfinite(y).all()
        self.zero=rms(self.y)
        self.blocks={k:np.full(shape,np.nan)for k,shape in self.index.dims.items()}
        self.chosen={}
        self.done=set()

    def append(self,pair,key,e):
        ident=(pair,key)
        assert ident not in self.done
        self.done.add(ident)
        r,s=self.index.reduce(e)
        idx=(slice(None),slice(None))if pair is None else pair
        self.blocks["cluster"][idx+(POS[key],)]=r
        self.blocks["slice"][idx+(POS[key],)]=s

    def fixed(self,k,p):
        assert k in A.STATIC
        self.append(None,k,rms(p-self.y))

    def fitted(self,i,k,c,data):
        pair=(A.CLOCKS.index(c),i)
        err=np.stack([rms(p-self.y)for p in data["pred"]])
        for rule,e in zip(A.columns(k),err):
            self.append(pair,k+"."+rule,e)
        if k not in A.FEATURED:return
        # Re-evaluate the other readers with exactly the primary's layout,
        # preserving temporal vs spatial choices for every window.
        if k==A.PRIMARY:self.chosen[pair]=data["layout"][0].astype(int)
        else:
            assert k in A.REPLAY
            other=err[F+self.chosen[pair],np.arange(A.RECORDS)]
            self.append(pair,k+".Replay",other)
        for h,j in enumerate(self.index.panels):
            key=pair+(A.FEATURED.index(k),h)
            self.blocks["policy"][key]=regret(err[:,j],data["layout"][:,j])
            cal=confidence(err[0,j],self.zero[j],data["confidence"][0,j])
            for name,a in zip(("calibration","bins","retained"),cal):self.blocks[name][key]=a

    def finish(self):
        assert len(self.done)==len(A.TRAINED+REPLAYS)*16+len(A.STATIC)
        validate(self.blocks,self.index)
        return self.blocks


def sequence():
    # Decode the primary once per seed and clock, prior to same-site replay.
    order=(A.PRIMARY,)+tuple(k for k in A.MODELS if k!=A.PRIMARY)
    for i in range(8):
        for c in A.CLOCKS:
            for k in order:yield i,k,c
    for k in A.STATIC[3:]:yield -1,k,"static"


def validate(d,index):
    assert set(d)==set(index.dims)
    for k,v in d.items():
        assert v.shape==index.dims[k]and np.isfinite(v).all()and v.dtype==np.float64
    assert d["cluster"].min()>=0 and d["slice"].min()>=0
    assert len(set(sequence()))==len(list(sequence()))==16*len(A.MODELS)+4 and set(sequence())==set(R.inventory())
    for k in A.STATIC:
        a=d["cluster"][:,:,POS[k]]
        assert (a==a[0,0]).all()
    p,b,r,c=[d[k]for k in ("policy","bins","retained","calibration")]
    assert p[...,:4].min()>=0 and (p[...,:4].sum(-1)==A.SIZES).all()
    np.testing.assert_allclose(p[...,6],p[...,7]+p[...,8],rtol=2.e-11,atol=1.e-25)
    assert (p[...,6:9]>=0).all()and (p[...,4]<=A.SIZES).all()
    assert (p[...,15]+p[...,16]==A.SIZES).all()
    assert (b[...,0].sum(-1)==A.SIZES).all()and (r[...,-1,0]==A.SIZES).all()
    assert (c[...,0]==A.SIZES).all()and (c[...,1]==r[...,-1,3]).all()
    assert ((c[...,2:4]>=0.)&(c[...,2:4]<=1.)).all()
    np.testing.assert_allclose(r[...,-1,:],b.sum(-2),rtol=1.e-10,atol=1.e-24)
    for j,n in enumerate(A.SIZES):
        u,v=index.starts[j:j+2]
        z=d["cluster"][...,u:v].sum(-1)/n
        a=d["slice"][...,index.strata[:,0]==j].sum(-1)/n
        np.testing.assert_allclose(z,a,rtol=1.e-10,atol=1.e-24)
        assert z[0,0,HOLD]>0.
        np.testing.assert_allclose(c[...,j,6],z[0,0,HOLD],rtol=1.e-10,atol=1.e-24)
        for pos,name in enumerate(A.FEATURED):
            for ix,rule in ((5,"Learned"),):
                np.testing.assert_allclose(c[:,:,pos,j,ix],z[...,POS[name+"."+rule]],rtol=1.e-10,atol=1.e-24)
            for ix,rule in ((10,"Open"),(12,"Static"),(13,"Slope"),(14,"Uniform")):
                np.testing.assert_allclose(p[:,:,pos,j,ix],z[...,POS[name+"."+rule]],rtol=1.e-10,atol=1.e-24)


def pinned():
    base=Path(__file__).resolve().parents[1]
    path=base/"pins.sha256"
    for line in path.read_text().splitlines():
        h,k=line.split("  ")
        assert R.checksum(base/k)==h
    return R.checksum(path)


def export(dest,blocks,index,header):
    validate(blocks,index)
    payload={k+".npy":C.blob(a)for k,a in blocks.items()}
    hdr=dict(header,protocol=R.pin(A.manifest()),schema=digest(),index=index.meta,
             digests={k:R.sha(b)for k,b in payload.items()})
    payload["header.json"]=R.encode(hdr)
    R.save(dest,payload)
    return R.pin(hdr),R.checksum(dest)


def fetch(file,sha,index):
    payload=R.unpack(file,sha,[s+".npy"for s in DIM]+["header.json"])
    h=json.loads(payload.pop("header.json"))
    assert h["index"]==index.meta and h["schema"]==digest()and h["protocol"]==C.PROTOCOL
    assert h["digests"]=={k:R.sha(b)for k,b in payload.items()}
    d={k:C.array(payload[k+".npy"])for k in DIM}
    validate(d,index)
    return h,d


def run(home,canonical,path,request,dest):
    timer=time.perf_counter()
    script=pinned()
    doc,m,y,cpu,signature=C.unpack(path,request,canonical)
    root=home/("job"+C.CODE[:10])
    assert R.checksum(home/("src"+C.CODE[:10])/"pins.sha256")==C.CODE
    assert R.checksum(root/"access"/"readings.npy")==doc["release"]["file"]
    tables=Tables(m,y)
    for k,v in cpu.items():tables.fixed(k,v)
    for j,(i,k,c)in enumerate(sequence(),1):
        rec=doc["gpu"]["files"][R.identifier(i,k,c)]
        data,info=R.recover(R.forecasts(root,i,k,c),k,rec)
        if i<0:tables.fixed(k,data["pred"][0])
        else:tables.fitted(i,k,c,data)
        del data
        if j%40==0:print("scored",j,round(time.perf_counter()-timer,2),flush=True)
    blocks=tables.finish()
    header=dict(script=script,commitment=canonical,request=request,target=signature,
                code=C.CODE,mask=doc["release"]["file"],files=j,forecasts=len(tables.done)-len(REPLAYS)*16,
                replays=len(REPLAYS)*16)
    pin,archive=export(dest,blocks,tables.index,header)
    print("final",header["forecasts"],header["replays"],dest.stat().st_size,
          round(time.perf_counter()-timer,1),flush=True)
    return pin,archive
