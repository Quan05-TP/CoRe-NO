"""Recoverable and invisible changes under fixed external measurements."""
import csv
import numpy as np
import torch
from continuum25 import calibrate as C
from escape30 import stage,curriculum,laws
from . import pilot as P,explore as E,staging as S,development as X
from . import twins as T,transfer as U,plan as A


def write(path,rows):
    with path.open("w",newline="",encoding="utf8")as fp:
        w=csv.DictWriter(fp,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def reliability(p,y,prob,guarantee,source,support):
    err=T.rms(p[:,None]-y)
    win=err<T.rms(y)
    q=prob.ravel()
    shared=(p*p).sum(1)
    dot=(p*y.mean(1)).sum(1)
    possible=(2.*dot>shared)
    # A single forecast improves on zero for both signs iff the
    # common margin exceeds the unknown signed projection.
    gap=abs((p*(y[:,0]-y[:,1])).sum(1))
    both=2.*dot-shared>gap
    assert (both==win.all(1)).all()
    def brier(z):
        return np.square(z.ravel()[:,None]-win).mean()
    return dict(predicted=q.mean(),brier=brier(q),constant=brier(np.array([source])),
                confidence=abs(q-.5).mean(),mismatch=(win[:,0]!=win[:,1]).mean(),
                common=possible.mean(),meanTolerance=guarantee.mean(),near=support.mean(),
                above80=(q>=.8).sum(),highMiss=((q>=.8)&~win.all(1)).sum(),
                highBothFail=((q>=.8)&~win.any(1)).sum())


@torch.no_grad()
def evaluate(folder,dest,choices,seeds=P.SEEDS):
    torch.set_num_threads(1)
    with curriculum.exact():
        suites=list(T.suites())
        rows=[]
        raw=laws.make(A.MODE,"cuda",samples=(65536,32768),cheap=True)
        bank=raw,S.atlas.prepare(*X.read(folder,"memory")),S.carrier.init(A.MODE,"cuda"),E.dictionary(folder)
        (x,y,h),cal,test,tags=E.examples(folder)
        del test,tags
        a,b,r=cal
        v=torch.as_tensor(np.vstack([t[0] for t in suites]),device="cuda")
        q=S.context(v,bank)
        for name in choices:
            for seed in seeds:
                net=P.restore(folder/"plates",seed,name)
                lib=U.fit(stage.fields(net,x)[2],h,y,U.MODE)
                ua,la,da,_=S.resolve(net,a,r,lib,U.MODE)
                model=S.calibrate(a,C.core(ua),la,b,da,r[0])
                raw,logit,g=stage.fields(net,v)
                out,_,detail,_=S.transform(net,raw,logit,g,q,lib,U.MODE)
                p=C.core(out).double()
                prob,_,support,freq=S.chance(model,v,p,logit,detail,q[0])
                prob,support,detail,freq=[w.cpu().numpy() for w in (prob,support,detail,freq)]
                pred=p.cpu().numpy()
                start=0
                for u,w,t,meta in suites:
                    sl=slice(start,start+len(t))
                    start+=len(t)
                    d,guess=detail[sl],pred[sl]
                    obs=reliability(guess,t,prob[sl,0],d[:,69],freq[0],support[sl])
                    stat=T.score(guess,t)
                    only=T.score(d[:,:16],t)
                    rows.append(dict(model=name,seed=seed,**meta,**stat,**obs,
                                direct=only["skill"],oracle=T.score(w,t)["skill"]))
                assert start==len(v)
                print("twins",name,seed,len(rows),flush=True)
        write(dest,rows)
        return rows
