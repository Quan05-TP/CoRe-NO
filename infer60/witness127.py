"""Finite-sample test of the missing-lag theorem with and without drift.

Each latent example has two possible propagation signs. Draw current data
and noise only once to form the pair. No sensor-specific values are used
from a public archive. Use three separate experimental designs for the 20
exterior proxy windows and keep both outcomes in all calculations.
"""
from pathlib import Path
import numpy as np
import sys
from . import rank125 as r
from .registry import table
from .passage import difference

SEED=23520171
POWER=(.06,.18,.36,.48)
LENS=(0,1,2,4,8,12,20)
STAGES=("Aligned","Independent","Inverted")
GEOM=(33,81,97)


def design(g,dim,v):
    d=r.cv.offsets(g)[0][:dim]
    x=d[:,None]-d[None]
    return ((x==v).all(-1)|(x==-v).all(-1)).astype("d")


def case(g):
    picked=r.witness(g)
    pos=np.array([picked["x"],picked["y"]])
    x=r.shell.sensor(g,0)[0]
    p=np.array(r.l.CORE)
    w=p[:,None]-x[None]
    B=((w==pos).all(-1)|(w==-pos).all(-1)).astype("d")
    P=np.eye(16)-1./16.
    Q=P@B@difference(33).T
    return pos,Q


def path(g,amp,dim,count,seed):
    offset,Q=case(g)
    rng=np.random.default_rng(seed)
    mat=design(g,dim,offset)
    lam=np.linalg.eigvalsh(mat)
    lam=lam[np.abs(lam)>1.e-8]*amp
    assert (np.abs(lam)<1.).all()
    q=np.sum((Q*amp)**2)/16.
    h=lam/(1.-lam)
    # In the + law x_j has variance 1+lambda_j. Mirror by inversion
    # for a - law using the same normal draws to reduce simulation error.
    grand=[]
    chunk=1024
    for i in range(0,count,chunk):
        z=rng.standard_normal((min(chunk,count-i),20,len(lam)))**2
        lp=(z@h-.5*np.log((1.+lam)/(1.-lam)).sum()).cumsum(-1)
        lm=(z@(lam/(1.+lam))-.5*np.log((1.+lam)/(1.-lam)).sum()).cumsum(-1)
        both=np.stack((lp,lm),-1)
        grand.append(np.concatenate((np.zeros_like(both[:,:1]),both),1))
    L=np.concatenate(grand)[:,LENS,:]
    # Equal prior, posterior expectation of the unknown sign.
    sign=np.array([1.,-1.])
    decision=np.tanh(.5*L)
    rate=(.5+.5*np.sign(L)*sign).mean((0,2))
    assert rate[0]==.5
    if dim==33:assert np.max(abs(decision))==0.
    for mode in STAGES:
        value=decision*sign
        if mode=="Independent":risk=1.+decision**2
        elif mode=="Inverted":risk=(1.+value)**2
        else:risk=(1.-value)**2
        relative=np.mean(risk,2)*q
        for j,n in enumerate(LENS):
            yield dict(gap=g,sites=dim,amplitude=amp,drift=mode,windows=n,samples=count,
                 offsets=int(mat.sum()/2),eigenvalues=len(lam),prior=q,historySign=rate[j],
                 excess=relative[:,j].mean(),mcse=relative[:,j].std(ddof=1)/count**.5,
                 total=15./16.-q+relative[:,j].mean())


def run(root):
    rows=[]
    for g in (14,4):
        for dim in GEOM:
            for i,a in enumerate(POWER):
                rows.extend(path(g,a,dim,32768,SEED+10000*g+100*dim+i))
                for v in rows[-21:]:
                    if a==.18 and v["windows"]==20:
                        print(g,dim,v["offsets"],v["drift"],round(v["historySign"],4),round(v["excess"]/v["prior"],5))
    assert len(rows)==504
    table(root/"precision.csv",rows)


if __name__=="__main__":run(Path(sys.argv[1]))
