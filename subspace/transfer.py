"""Post-seal auxiliary diagnosis of band evidence for motion, no predictor selection."""
from pathlib import Path
import sys
import numpy as np
from candidate.score import table
from . import modes,predict,score


def contributions(v,t):
    residual=t-v.sum(1)
    level=(t*t).mean(1,keepdims=True)
    return (2*(residual[:,None]*v).mean(2)+(v*v).mean(2))/(level+.003)


def analyze(q,y):
    z=q[:,:,modes.panel.MASK].astype(float).reshape(len(q),75)
    z-=z.mean(1,keepdims=True)
    r,e,p,d,pr=modes.banks()
    log=-.25*(d+74*np.log((np.einsum("lij,ij->il",z@p,z)/74.).clip(1.e-15)))
    w=np.exp(log-log.max(1,keepdims=True))
    w/=w.sum(1,keepdims=True)
    def combine(maps):
        return np.einsum("il,ilks->iks",w,np.einsum("ij,lkjs->ilks",z,maps,optimize=True),optimize=True)
    temporal,spatial=[combine(pr[:,j,1]) for j in (0,1)]
    v=combine(r[:,1])
    speed=.70+.26*w[:,:32].sum(1)+.23*w[:,48:].sum(1)
    v*=speed[:,None,None]
    observed=z[:,-15:]-z[:,45:60]
    actual=y[:,1]-y[:,0]
    ext=[contributions(h,observed) for h in (temporal,spatial)]
    internal=contributions(v,actual)
    rows=[]
    for i in range(4):
        target=internal[:,i]
        row=dict(rank=i,internal=target.mean(),positive=float((target>0).mean()))
        for name,g in zip(("time","space"),ext):
            score=g[:,i]
            row[name]=score.mean()
            row[name+"_sd"]=score.std()
            row[name+"_r"]=np.corrcoef(score,target)[0,1] if score.std()>1.e-9 and target.std()>1.e-9 else None
        rows.append(row)
    return rows


def run(base,output,pin):
    if score.seal(base)!=pin:
        raise ValueError("inventory changed")
    rows=[]
    for t in predict.TASKS:
        q,mu,sd,_=predict.read(base,t)
        ids,y,_=score.raw(base,t)
        rows.extend(dict(task=t,**r) for r in analyze(q,(y-mu)/sd))
    table(output,rows)


if __name__=="__main__":
    run(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
