"""Exercise the offline verifier on simulated data only."""
import sys,tempfile
from pathlib import Path
from unittest.mock import patch
import numpy as np
from observatory.h15.ranges import read
from observatory.h15.publish import equal
from . import matrix as B,score,tournament as T,outcomes as O,assess

def simulate(seed=67109):
    rng=np.random.default_rng(seed)
    def f(*s):return rng.normal(size=s)
    n=B.QUERY_N
    block=np.repeat(["inclusions","discontinuous","maze","forced","volume","smoke"],O.cohort.SIZES)
    units=np.r_[np.arange(800),np.repeat(800+np.arange(39),8)]
    shard=np.r_[np.repeat(np.arange(6),100),np.repeat(6+np.arange(40),5),np.repeat(46+np.arange(39),8)]
    seq=f(n,6,10,10)
    join=dict(response=f(n,16),inputs={k:f(n,75)for k in B.PLANS},
              inv=np.arange(n),proof=dict(primary=B.NOMINEES[0]),block=block,
              units=units,subsets=O.split(),shard=shard,sequence=seq,hidden=seq[:,[0,2,3,4,5]])
    def policy(d,mode):
        v=np.zeros((8,n,2))
        v[np.arange(8)[:,None],np.arange(n),np.arange(n)%2]=1.
        return dict(action=v.argmax(2),value=v,design=f(8,2),legacy=1-v,proxy=f(8,n,2,16))
    def pull(d,mode,arm,field=False):
        def get(j):
            p=f(8,n,16)
            if field:
                a=dict(hidden=rng.normal(size=(8,n,500)))
                if arm in ("Rim.Joint","Dual.Rim"):
                    r=rng.uniform(size=(8,n,3))
                    r[:,:,1]*=r[:,:,0]
                    a.update(Off=.73*a["hidden"],fit=r)
                if arm in ("Transfer.Joint","Dual.Transfer"):
                    a.update(Single=.64*a["hidden"],Uniform=.87*a["hidden"],Separate=1.13*a["hidden"])
                if arm=="Flow.Joint":
                    a.update(paths=f(8,n,3,16),weights=np.full((8,n,3),1./3.))
                return a
            if arm==B.NOMINEES[0]:p=(.25+.29*(np.arange(n)[:,None]%2!=j))*p+d["response"]
            score=f(8,n,21)
            score[...,0]=0
            return dict(raw=p,prob=rng.random(p.shape),credit=f(*p.shape),soft=rng.random(p.shape),
                        utility=score,decision=assess.A[score.argmax(2)],
                        rate=np.full_like(p,.49),early=p+rng.normal(0,.05,p.shape))
        return {k:get(j)for j,k in enumerate(B.PLANS)}
    def classic(d,mode):
        for arm in B.CLOSED:
            yield arm,{k:dict(raw=f(8,n,16)*(arm!="Hold"))for k in B.PLANS}
    return join,policy,pull,classic

def run(n):
    join,policy,pull,classic=simulate()
    with tempfile.TemporaryDirectory()as folder:
        target=Path(folder)
        with patch.object(O,"policy",policy),patch.object(O,"pull",pull),patch.object(O,"classic",classic):
            a=score.material(join,target,n)
        r=T.restore(target/"risk",join["proof"]["primary"],n)
        equal(a,r)
        risks={}
        for mode in B.REGIMES:
            b=read(target/"risk"/(mode+".npz"))
            risks[mode]=dict(zip(b["methods"],b["rmse"]))
        score.transfer(risks,b,n)
        if not all(a["verdict"].values()):raise AssertionError(a["verdict"])
        print("simulated restoration only",len(a["tests"]),len(list(target.rglob("*"))))
if __name__=="__main__":run(int(sys.argv[1])if len(sys.argv)>1 else 128)
