"""End-to-end rehearsal of diagnostics and independent score replay on fake observations."""
import sys,json,tempfile
from pathlib import Path
from unittest.mock import patch
import numpy as np
from observatory.h15.ranges import write
from . import blind_protocol as B,score,tournament as T,outcomes as O

def simulate(seed=879):
    rng=np.random.default_rng(seed)
    def f(*s):return rng.normal(size=s)
    block=np.asarray(["inclusions"]*400+["discontinuous"]*400+["VariableHeat"]*200)
    subsets=T.subset_meta(block)
    join=dict(response=f(1000,16),inputs={k:f(1000,75)for k in B.PLANS},
              inv=np.arange(1000),proof=dict(primary=B.NOMINEES[0]),block=block,
              units=np.arange(1000),subsets=subsets,time=f(200,3),amplitude=f(200))
    def policy(d,mode):
        v=f(8,1000,2)
        return dict(action=v.argmax(2),value=v,design=f(8,2))
    def pull(d,mode,arm):
        def get():
            p=f(8,1000,16)
            if arm==B.NOMINEES[0]:p=.25*p+d["response"]
            pred={k:p+rng.normal(0,.05,p.shape)for k in (*T.DECISIONS,"early")}
            return dict(raw=p,prob=rng.random(p.shape),margin=f(*p.shape),gain=f(*p.shape),
                        rate=np.full_like(p,.49),**pred)
        return {k:get()for k in B.PLANS}
    def classic(d,mode):
        for arm in B.CLOSED:
            yield arm,{k:dict(raw=f(8,1000,16)*(arm!="Hold"))for k in B.PLANS}
    return join,policy,pull,classic

def run(n):
    join,policy,pull,classic=simulate()
    with tempfile.TemporaryDirectory()as folder:
        target=Path(folder)
        with patch.object(O,"policy",policy),patch.object(O,"pull",pull),patch.object(O,"classic",classic):
            a=score.material(join,target,n)
        r=T.restore(target/"risk",join["proof"]["primary"],n)
        write(target/"tournament.json",r)
        assert r["verdict"]==a["verdict"]
        assert all(a["verdict"].values())
        print("simulated restoration only",len(a["tests"]),len(list(target.rglob("*"))))
if __name__=="__main__":run(int(sys.argv[1])if len(sys.argv)>1 else 128)
