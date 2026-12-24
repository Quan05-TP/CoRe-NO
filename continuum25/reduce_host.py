"""Make sufficient statistics at the archive, requiring NumPy only.

Release is a separate, explicit command after signing the predictions.
Stream only one model pair, both arrays and diagnostic fields at a time.
Retain RMSE per case, sums of squared errors per independent simulation
file and aggregated test statistics. No parameter fitting occurs here.
"""
from pathlib import Path
import sys,time,json
import numpy as np
from . import geometry as g, pathwise as P, ambiguity as A, reliability as B, custody
R,H,I,E=g.R,g.H,g.I,g.E
AUX="aux"
FILES=("external.npy","signed.npy","stratified.npy")


class Losses:
    def __init__(self,y,arms,n):
        self.y=y
        self.base=g.contrast(y[g.LOOK:])
        self.bins=list(g.signed_bins())
        self.arms=arms
        self.n=n
        dim=(3,n)
        self.ext=np.full((*dim,g.LOOK,len(arms)),np.nan)
        self.sim=np.full((*dim,3,g.G,3,len(arms)),np.nan)
        self.parts=np.full((*dim,len(self.bins),3,len(arms)),np.nan)

    def add(self,k,rep,j,p):
        assert p.shape==self.y.shape==(g.TOTAL,16)and p.dtype==np.float64
        self.ext[k,rep,:,j]=g.rms(p[:g.LOOK]-self.y[:g.LOOK])
        loss=g.norm2(g.contrast(p[g.LOOK:])-self.base).reshape(3,g.G,4,3)
        self.sim[k,rep,:,:,:,j]=loss.sum(2)
        for i,(f,level,age,sel)in enumerate(self.bins):
            self.parts[k,rep,i,:,j]=loss[f,sel].sum(0)

    def finish(self,path):
        for k,(f,level,age,sel)in enumerate(self.bins):
            if level==age=="all":
                np.testing.assert_allclose(self.parts[:,:,k],self.sim[:,:,f].sum(2),
                                           atol=1.e-22,rtol=1.e-11)
        for name,v in zip(FILES,(self.ext,self.sim,self.parts)):
            assert v.min()>=0.
            g.array(path/name,v)
        return list(FILES)


def acquired(s,path):
    estimates=np.empty((len(I.MODES)+1,len(R.AUX),g.LOOK))
    pilot=s.mask[:g.LOOK]
    rows=[]
    for j,arm in enumerate(R.AUX):
        for i,m in enumerate(I.MODES):
            with s.npz(f"replay_{m}_844031_{arm}.npz")as z:
                assert str(z["input"])==s.doc["replay"][m]
                y=z["output"][g.EXTERNAL].astype(np.float64)
            estimates[i+1,j]=g.rms(y-s.y[:g.LOOK])
        estimates[0,j]=g.by_policy(pilot,0,estimates[1,j],estimates[2,j])
        for i,m in enumerate(("pilot",*I.MODES)):
            for panel,sl in R.CUT.items():
                a=estimates[i,j,sl]
                b=g.rms(s.y[sl])
                rows.append(dict(reader="Evolution."+arm,policy=m,panel=panel,
                                 cases=len(a),**g.summary(a[None],b)))
    g.array(path/"replay.npy",estimates)
    g.table(path/"replay.csv",rows)
    return ["replay.npy","replay.csv"]


def controls(s,path):
    loss=Losses(s.y,R.REF,1)
    price=[]
    for j,arm in enumerate(R.REF):
        pair=[]
        for m in R.LAYOUTS:
            a,seconds=s.reference(m,arm)
            pair.append(a)
            if arm in R.NUMERIC:
                t=s.doc["analytical"][m+"_"+arm+".npz"]
                assert seconds==t["seconds"]
                cost=t["setup"],t["training"]
            else:
                cost=0.,0.
            price.append(dict(reader=arm,layout=m,setup=cost[0],training=cost[1],
                              prediction=seconds,cases=g.TOTAL))
        for k in range(3):
            loss.add(k,0,j,g.by_policy(s.mask,k,*pair))
    assert np.array_equal(loss.ext[0,0,:,0],g.rms(s.y[:g.LOOK]))
    assert np.array_equal(loss.ext[0,0,:,0],loss.ext[2,0,:,0])
    assert np.array_equal(loss.sim[0,0,:,:,:,0],loss.sim[1,0,:,:,:,0])
    g.table(path/"analytical.csv",price)
    g.array(path/"decision.npy",s.mask)
    files=loss.finish(path)+["decision.npy","analytical.csv"]
    files+=acquired(s,path)
    files+=A.obstructions(path,s.x,s.y,s.mask)
    return files


def budget(s,part,path):
    assert part in R.BUDGETS
    t=time.monotonic()
    loss=Losses(s.y,R.READERS,g.NS)
    phase=P.Paths(s.strip)
    reliability=B.Calibration(s.y)
    counter=A.Transfer(s.x,s.y,s.mask)
    for i,seed in enumerate(R.SEEDS):
        for j,arm in enumerate(R.NAMES):
            pair=[s.read(m,arm,seed,part)for m in R.LAYOUTS]
            def use(name):
                return g.by_policy(s.mask,k,pair[0][name],pair[1][name])
            if arm in g.PROFILES:
                phase.add(i,arm,pair,s.mask[:g.LOOK])
            for k in range(3):
                p,factor=use("deep"),use("factor")
                loss.add(k,i,2*j,p)
                loss.add(k,i,2*j+1,p*factor[:,None])
                if arm==H.BUS:
                    reliability.add(i,k,p,use("features"),use("logits"))
                    counter.add(i,k,p,use("action"),factor,
                                pair[k-1]["frozen"]if k else None)
        print(part,i+1,"of",g.NS,len(s.consumed),round(time.monotonic()-t,2),flush=True)
    # The full unadjusted and adjusted primary appear also in a second
    # calculation on the two fixed policies. Check every contrast.
    for j,key in enumerate(("full","adjusted")):
        np.testing.assert_allclose(loss.sim[1:,...,j],counter.bank[...,A.IDENTITY.index(key)],
                                   rtol=1.e-12,atol=0.)
    v=loss.finish(path)
    v+=phase.finish(path,part)
    v+=reliability.finish(path,part)
    v+=counter.finish(path)
    return v


def score(home,pin,archive,expected,part,destination,folder):
    assert part in (AUX,*R.BUDGETS)
    path=folder/part
    path.mkdir(parents=True,exist_ok=True)
    s=custody.Scorer(home,pin,archive,expected)
    files=controls(s,path)if part==AUX else budget(s,part,path)
    assert len(set(files))==len(files)
    s.manifest(part,path,files)
    g.archive(path,[*files,"index.json"],destination)


if __name__=="__main__":
    score(Path(sys.argv[1]),sys.argv[2],Path(sys.argv[3]),sys.argv[4],
          sys.argv[5],Path(sys.argv[6]),Path(sys.argv[7]))
