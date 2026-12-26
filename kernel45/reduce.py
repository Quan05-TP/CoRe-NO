"""Re-evaluate retained records and match the policy at fixed readings.

Consumes post-release H43 and H44 receipts. No training dependency,
no need to copy any outcome arrays into the training workspace.
"""
import json,time
from pathlib import Path
import numpy as np
from design43 import records as R,scoring as A
from alias44 import scoring as B
from . import protocol as P,verify as V

SETS={"h43":A,"h44":B}
NEW=tuple(k+"."+a for k in P.FIT for a in P.columns(k))
NOMINEE=P.PRIMARY+".Learned"
METER=A.METER
POLICY=("timeTime","timeSpace","spaceTime","spaceSpace","hit","oracle","secondGap",
        "firstGap","changed","gain","timeFirst","nextTime","nextBetter","nextTies")
DIRECTIONS=("size","positive","oracle","harm","harmAtNegative","dot","sqpred","sqtrue")
SHAPE=(2,8)
assert len(NEW)==40 and A.METER==B.METER and A.QUOTAS==B.QUOTAS


def names(g):
    peers=P.FEATURED[1:]+SETS[g].A.FEATURED
    return NEW+P.STATIC+tuple(k+".AtEvolve"for k in peers)


def policy(err,u):
    n=len(u[0])
    a=u[0].astype(int)
    first=a//2
    switched=a%2
    own=err[0]
    forced=err[2:6]
    alt=forced[a^1,np.arange(n)]
    chosen=forced[a,np.arange(n)]
    oracle=forced.min(0)
    second=np.minimum(chosen,alt)
    assert np.array_equal(first,u[1]//2)
    return [*np.bincount(a,minlength=4),(chosen==oracle).sum(),oracle.mean(),
            (chosen-second).mean(),(second-oracle).mean(),(a!=u[1]).sum(),
            (err[1]-own).mean(),(first==0).sum(),(switched==0).sum(),
            (chosen<alt).sum(),(chosen==alt).sum()]


def direction(v,y,e,hold):
    # A signed direction can be too long, too short or point away.
    # A nonnegative oracle rescaling bounds gains from magnitude alone.
    v=np.asarray(v,float)
    dot=(v*y).mean(1)
    sq=(v*v).mean(1)
    a=np.divide(dot.clip(0.),sq,out=np.zeros_like(dot),where=sq>0.)
    oracle=A.rms(a[:,None]*v-y)
    assert np.all(oracle<=np.minimum(hold,e)+1.e-9*(1.+hold+e))
    harm=np.maximum(0.,e-hold)
    return np.array([np.sqrt(sq),dot>0.,oracle,harm,harm*(dot<=0.),dot,sq,hold**2])


def dims(g,index):
    s=SETS[g]
    h=len(names(g))
    v=len(P.FEATURED)
    return dict(cluster=SHAPE+(h,s.G),slice=SHAPE+(h,index.n),
                cal=SHAPE+(len(P.FIT),s.P,len(METER)),
                bins=SHAPE+(v,s.P,A.BINS,len(A.CUT)),
                kept=SHAPE+(v,s.P,len(A.QUOTAS),len(A.CUT)),
                decision=SHAPE+(v,s.P,len(POLICY)),
                direction=SHAPE+(h,s.P,len(DIRECTIONS)))


class Report:
    def __init__(self,g,m,y):
        self.group=g
        self.s=SETS[g]
        self.index=self.s.Index(m)
        self.y=y.astype(float)
        self.hold=A.rms(self.y)
        self.key={k:i for i,k in enumerate(names(g))}
        assert len(self.key)==len(names(g))
        self.d={k:np.full(t,np.nan)for k,t in dims(g,self.index).items()}
        self.complete=set()

    def add(self,pair,k,z):
        assert (pair,k)not in self.complete
        self.complete.add((pair,k))
        e=A.rms(z-self.y)
        where=((slice(None),)*2 if pair is None else pair)+(self.key[k],)
        self.d["cluster"][where],self.d["slice"][where]=self.index.reduce(e)
        v=direction(z,self.y,e,self.hold)
        self.d["direction"][where]=np.stack([v[:,j].sum(1)for j in self.index.panels])
        return e

    def fit(self,pair,k,d,layout=None):
        assert k in P.FIT
        errs=np.stack([self.add(pair,k+"."+a,z)for a,z in zip(P.columns(k),d["pred"])])
        if k in P.FEATURED[1:]:
            self.add(pair,k+".AtEvolve",d["pred"][2+layout,np.arange(len(layout))])
        for p,j in enumerate(self.index.panels):
            where=pair+(P.FIT.index(k),p)
            a,b,c=self.s.confidence(errs[0,j],self.hold[j],d["confidence"][j])
            self.d["cal"][where]=a
            if k in P.FEATURED:
                assert P.FEATURED.index(k)==P.FIT.index(k)
                self.d["bins"][where]=b
                self.d["kept"][where]=c
                self.d["decision"][where]=policy(errs[:,j],d["plan"][:,j])
        if k==P.PRIMARY:
            return d["plan"][0].astype(int)
        return layout

    def finish(self):
        assert len(self.complete)==16*(len(self.key)-len(P.STATIC))+len(P.STATIC)
        validate(self.group,self.d,self.index)
        return self.d


def validate(g,d,index):
    s=SETS[g]
    assert set(d)==set(dims(g,index))
    for k,shape in dims(g,index).items():
        x=d[k]
        assert x.shape==shape and x.dtype==np.float64 and np.isfinite(x).all(),k
    for k in ("cluster","slice","bins","kept"):
        assert d[k].min()>=0.
    np.testing.assert_allclose(d["cluster"].sum(-1),d["slice"].sum(-1),rtol=2.e-10,atol=1.e-12)
    for n in P.STATIC:
        a=d["cluster"][:,:,names(g).index(n)]
        assert (a==a[0,0]).all()
    for j,n in enumerate(s.A.SIZES):
        assert (d["cal"][...,j,0]==n).all()
        assert (d["decision"][...,j,:4].sum(-1)==n).all()
        assert (d["bins"][...,j,:,0].sum(-1)==n).all()
        assert (d["kept"][...,j,-1,0]==n).all()
        v=d["cluster"][...,index.starts[j]:index.starts[j+1]].sum(-1)/n
        for i,k in enumerate(P.FIT):
            est=v[:,:,names(g).index(k+".Learned")]
            np.testing.assert_allclose(est,d["cal"][:,:,i,j,5])
            if k in P.FEATURED:
                np.testing.assert_allclose(est+d["decision"][:,:,i,j,9],v[:,:,names(g).index(k+".Open")])
                a=d["decision"][:,:,i,j]
                np.testing.assert_allclose(a[:,:,5:8].sum(-1),est,atol=2.e-6,rtol=2.e-5)


def previous(home,g,doc,tab,pair,layout):
    c,i=pair
    s=SETS[g]
    clock=P.CLOCKS[c]
    root=home/("job"+P.CODES[g][:10])
    for k in s.A.FEATURED:
        a=doc["files"][R.identifier(i,k,clock)]
        d,_=s.R.recover(R.forecasts(root,i,k,clock),k,a)
        b=d["pred"][s.F+layout,np.arange(len(layout))]
        tab.add(pair,k+".AtEvolve",b)


def body(home,g,doc,tab,root,header):
    for i,key in enumerate(P.STATIC):
        a=V.lookup(root,header,g,i,key,"static")
        tab.add(None,key,a["pred"][0])
        for j,c in enumerate(P.CLOCKS):
            layout=None
            for k in P.FIT:
                data=V.lookup(root,header,g,i,k,c)
                layout=tab.fit((j,i),k,data,layout)
            previous(home,g,doc,tab,(j,i),layout)
        print("checked",g,i,len(header["files"]),flush=True)
    return tab.finish()


def schema(g):
    return dict(protocol=V.PROTOCOL,old=SETS[g].digest(),methods=names(g),meter=METER,
                policy=POLICY,direction=DIRECTIONS,quotas=A.QUOTAS,columns=A.CUT)


def payload(g,data):
    return {g+"_"+k+".npy":A.C.blob(a)for k,a in data.items()}


def run(home,requests,dest):
    t0=time.monotonic()
    old={}
    groups={}
    for g,s in SETS.items():
        pin,sha=requests[g]
        file=Path("Targets"+g[1:]+pin[:10]+".zip")
        doc,m,y,cpu,signature=s.C.unpack(file,sha,pin)
        assert not cpu["Hold"].any()
        old[g]=doc["gpu"]
        groups[g]=(m,y,signature)
    root,header=V.training(home,old)
    blobs={}
    header["archives"]={}
    for g,(m,y,signature) in groups.items():
        tab=Report(g,m,y)
        data=body(home,g,old[g],tab,root,header)
        blobs.update(payload(g,data))
        header["archives"][g]=dict(index=tab.index.meta,target=signature,
                     request=requests[g],schema=R.pin(schema(g)))
        del data,tab
    assert len(header["files"])==400
    header["hash"]={k:R.sha(b)for k,b in blobs.items()}
    blobs["header.json"]=R.encode(header)
    R.save(dest,blobs)
    print("files",len(header["files"]),len(header["fits"]),round(time.monotonic()-t0,2),flush=True)
    return R.pin(header),R.checksum(dest)


def fetch(path,sha,indices):
    keys=[g+"_"+k+".npy"for g,j in indices.items()for k in dims(g,j)]
    z=R.unpack(path,sha,keys+["header.json"])
    h=json.loads(z.pop("header.json"))
    assert h["code"]==V.CODE and h["protocol"]==V.PROTOCOL
    assert len(h["files"])==400 and len(h["fits"])==96
    assert h["hash"]=={k:R.sha(b)for k,b in z.items()}
    d={}
    for g,j in indices.items():
        assert h["archives"][g]["index"]==j.meta and h["archives"][g]["schema"]==R.pin(schema(g))
        d[g]={k:A.C.array(z[g+"_"+k+".npy"])for k in dims(g,j)}
        validate(g,d[g],j)
    return h,d
