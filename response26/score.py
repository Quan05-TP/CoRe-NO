"""H26 loss audit on the storage host, using only NumPy.

No forecast is run by this module. All data are read from pinned
immutable files. Return enough information to reproduce paired and
clustered draws for every entrant without revealing raw field labels.
"""
from pathlib import Path
import numpy as np
from . import custody as Y
from continuum25 import geometry as G
A,I,Q,H,P,X,R=Y.A,Y.I,Y.Q,Y.H,Y.P,Y.X,Y.R
PUBLIC=Q.PUBLIC
U=P.READERS+R.REF
V=U+Y.LEGACY
BASE=U.index("Hold")
ID=U.index(P.CHOICE)
OLD=U.index(R.PRIMARY)
N=len(P.SEEDS)
L=len(R.POLICIES)
NF=Q.NFILE
FULL=Q.TOTAL
BINS=np.asarray([Q.E.level(i,d)for i,d in Q.blocks()])
assert U==V[:len(U)] and len(set(V))==len(V) and N==8 and L==3
assert BASE==2*len(P.ALL) and (np.bincount(BINS)==56).all()
assert Q.SIGNED==3*NF*Q.NQ*4 and Q.NQ==8 and PUBLIC==944
assert ID==0 and R.POLICIES==("pilot","Twelve","Thermal1Now")
ALLSL={**X.CUT,**{k:slice(PUBLIC+i*Q.NROW,PUBLIC+(i+1)*Q.NROW)
                  for i,k in enumerate(I.FAMILIES)}}


def energy(z):
    return G.norm2(G.contrast(z)).reshape(3,NF,8,3)


def parts(z):
    # Retain the age dimension for plume, using a file as a unit.
    a=energy(np.ascontiguousarray(z,dtype=float))
    u=a.reshape(3,NF,4,2,3).sum(2)
    assert np.allclose(a.sum(2),u.sum(2),rtol=1.e-12,atol=1.e-23)
    return u


def check_arm(file,doc):
    assert doc["files"][file.name]==A.stamp(file)


def loading(folder,doc,arm,seed,budget):
    pair=[]
    for m in P.MODES:
        file=folder/(R.key(m,arm,seed,budget)+".npz")
        check_arm(file,doc)
        with np.load(file,allow_pickle=False)as z:
            d={k:z[k]for k in z.files}
        A.verify(d,arm)
        pair.append(d)
    return pair


def nonneural(folder,doc,refs):
    data=dict(refs)
    for m in P.MODES:
        data[m,"Hold"]=np.zeros((FULL,16))
        for k in R.NUMERIC:
            f=folder/(m+"_"+k+".npz")
            check_arm(f,doc)
            with np.load(f,allow_pickle=False)as t:
                assert str(t["mode"])==m and str(t["arm"])==k
                assert str(t["input"])==doc["inputs"][m]
                data[m,k]=t["output"][A.order()].astype(float)
    assert set(data)=={(m,n)for m in P.MODES for n in R.REF}
    assert all(t.shape==(FULL,16) and np.isfinite(t).all()for t in data.values())
    return data


def join(pair,mask,key,k):
    a,b=pair
    v,w=a[key],b[key]
    return np.ascontiguousarray(G.by_policy(mask[:len(v)],k,v,w),dtype=float)


def verify_policy(value,mask):
    # Shuffled recruitment must not mix predictions across examples.
    # Signed actions are combined on the quartet *after* policy selection.
    assert value.shape[:3]==(L,N,PUBLIC)
    for j in range(N):
        assert np.array_equal(value[0,j],G.by_policy(mask[:PUBLIC],0,*value[1:,j]))


def validate(field,contrast,mask):
    assert field.shape==(L,N,PUBLIC,len(V))
    assert contrast.shape==(L,N,3,NF,2,3,len(U))
    assert np.isfinite(field).all() and np.min(field)>=0.
    assert np.isfinite(contrast).all() and np.min(contrast)>=0.
    assert np.array_equal(field[...,BASE],np.broadcast_to(field[0,0,:,BASE],field.shape[:-1]))
    assert np.array_equal(contrast[...,BASE],np.broadcast_to(contrast[0,0,...,BASE],contrast.shape[:-1]))
    for s in X.CUT.values():
        assert field[0,0,s,BASE].mean()>0.
    assert contrast[0,0,...,BASE].sum((1,2)).min()>0.
    for a in (field,contrast):
        ref=a[...,BASE:len(U)]
        assert np.array_equal(ref,np.broadcast_to(ref[:,:1],ref.shape))
    verify_policy(field,mask)


class Cases:
    def __init__(self,external,paired,mask,old):
        assert external.shape==(PUBLIC,160) and paired.shape==(Q.SIGNED,160)
        assert mask.shape==(FULL,) and mask.dtype==bool
        self.y=np.ascontiguousarray(np.concatenate((external,paired))[:,I.CORE],dtype=float)
        self.mask=mask
        self.field=np.full((L,N,PUBLIC,len(V)),np.nan)
        self.contrast=np.full((L,N,3,NF,2,3,len(U)),np.nan)
        for k in range(L):
            for i in range(N):
                self.field[k,i,:,len(U):]=G.by_policy(mask[:PUBLIC],k,*old[:,i])
        self.first=G.contrast(self.y[PUBLIC:])
        self.h=G.region_power(self.y)
        self.unscaled=G.rms(self.y)
        self.choices=np.zeros((N,len(U)),int)

    def record(self,name,i,pair):
        j=U.index(name)
        u,v=pair
        assert u.shape==v.shape==(FULL,16)
        assert not self.choices[i,j]
        for k in range(L):
            p=G.by_policy(self.mask,k,u,v)
            e=np.ascontiguousarray(p-self.y)
            self.field[k,i,:,j]=G.rms(e[:PUBLIC])
            self.contrast[k,i,...,j]=parts(e[PUBLIC:])
            if i==0 and k==0:
                delta=G.contrast(p[PUBLIC:])-self.first
                got=G.norm2(delta).reshape(3,NF,4,2,3).sum(2)
                np.testing.assert_allclose(got,self.contrast[k,i,...,j],rtol=1.e-9,atol=1.e-20)
        self.choices[i,j]+=1

    def fit(self,arm,i,pair):
        raw=[v["deep"].astype(float)for v in pair]
        adj=[p*v["factor"][:,None]for p,v in zip(raw,pair)]
        self.record(arm+".raw",i,raw)
        self.record(arm+".adjusted",i,adj)

    def classical(self,refs):
        for k in R.REF:
            j=U.index(k)
            self.record(k,0,[refs[m,k]for m in P.MODES])
            self.field[:,1:,:,j]=self.field[:,:1,:,j]
            self.contrast[:,1:,...,j]=self.contrast[:,:1,...,j]
            self.choices[:,j]=1

    def finish(self,dest):
        assert np.all(self.choices==1)
        validate(self.field,self.contrast,self.mask)
        assert np.array_equal(self.unscaled[:PUBLIC],self.field[0,0,:,BASE])
        assert np.array_equal(self.contrast[0,0,...,BASE],parts(self.y[PUBLIC:]))
        for name,data in (("field",self.field),("contrast",self.contrast),("choice",self.mask)):
            G.array(dest/(name+".npy"),data)


def evaluate(home,pin,archive,digest,budget,dest):
    from . import diagnostics as D
    assert budget in P.CLOCKS
    doc,ext,old,mask,refs=Y.packet(home,pin,archive,digest)
    folder=P.predict_root(home,doc["code"])
    paired=Y.paired(home)
    cases=Cases(ext,paired,mask,old)
    audit=D.Observer(cases,ext)
    cases.classical(nonneural(folder,doc,refs))
    for i,seed in enumerate(P.SEEDS):
        for arm in P.ALL:
            pair=loading(folder,doc,arm,seed,budget)
            cases.fit(arm,i,pair)
            audit.add(arm,i,pair)
        print(budget,"verified replicate",i,flush=True)
    cases.finish(dest)
    audit.save(dest)
    names=sorted(p.name for p in dest.glob("*.npy"))
    assert names==sorted(D.FILES+("choice.npy","field.npy","contrast.npy"))
    return H.receipt(dest/"verified.json",dict(code=doc["code"],commitment=pin,packet=digest,
                        clock=budget,files={k:A.stamp(dest/k)for k in names}))
