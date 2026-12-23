"""End-to-end exercise with artificial predictions. No files from a real cohort."""
import numpy as np
import contextlib,io
import tempfile
from pathlib import Path
from unittest import TestCase,mock
from . import assess as A,tournament as T,score as S,matrix as B,outcomes as O,cohort as C


def layout():
    g=np.random.default_rng(753)
    n=C.N
    a=np.arange(n)
    label=np.repeat(["Wave-Layer","Wave-Gauss","Forced","Volume","inclusions","discontinuous","maze"],C.SIZES)
    block=np.repeat(np.arange(6),50)
    shard=np.r_[0*a[:240],1+0*a[:240],2+a[:200]//5,42+a[:160]//8,62+block]
    unit=np.r_[a[:680],680+a[:160]//8,700+a[:300]]
    x={k:g.normal(size=(n,75))for k in B.PLANS}
    h=g.normal(size=(n,5,10,10))
    y=h[:,-1,3:7,3:7].reshape(n,16)
    return dict(hidden=h,response=y,proof=dict(primary=B.NOMINEES[0]),inputs=x,block=label,
        units=unit,shard=shard,subsets=O.split())


def simulated(job):
    n=B.QUERY_N
    g=np.random.default_rng(30211)
    def policy(*args):
        p=g.normal(size=(8,n,2))
        return dict(value=p,legacy=p,action=p.argmax(2),design=p.mean(1),proxy=g.normal(size=(8,n,2,16)))
    def inputs(join,mode,arm,field=False):
        def sample():
            if field:
                h=g.normal(size=(8,n,500)).astype("f4")
                out=dict(hidden=h)
                if arm.startswith(("Scenarios.","Shelter.")):
                    out.update(paths=g.normal(size=(8,n,4,16)),weights=np.full((8,n,4),.25))
                if arm.startswith("Shelter."):out["support"]=g.random((8,n,1))
                if arm=="Rim.Joint":out.update(Off=h,fit=g.random((8,n,3)))
                for k in B.SWITCHES.get(arm,()):out[k]=h
                return out
            q=g.normal(size=(8,n,16))
            val=g.normal(size=(8,n,21))
            return dict(raw=q,early=q,prob=g.random(q.shape),rate=g.random(q.shape),
                utility=val,decision=A.A[val.argmax(-1)],credit=q,soft=q)
        return {k:sample()for k in B.PLANS}
    def classic(join,mode):
        for k in ("Hold","Trace"):
            yield k,{name:dict(raw=np.zeros((8,n,16)))for name in B.PLANS}
    names=(B.NOMINEES[0],B.NOMINEES[0]+"Bare","Scenarios.Free","Shelter.Joint","Rim.Joint","Flow.Free")
    with contextlib.ExitStack()as env:
        for k,v in {"NOMINEES":names[:1],"ARMS":dict.fromkeys(B.REGIMES,names),
                    "MAIN":names,"REF":names[:1],"CLOSED":("Hold","Trace")}.items():
            env.enter_context(mock.patch.object(B,k,v))
        for k,v in {"policy":policy,"pull":inputs,"classic":classic}.items():
            env.enter_context(mock.patch.object(O,k,v))
        job()


class Scoring(TestCase):
    def test_layout_action(self):
        z=np.zeros((8,20,16))
        p=np.zeros((8,20,2))
        p[:,:5,1]=1.
        policy=dict(action=p.argmax(2),legacy=p,value=p,design=p.mean(1),
            proxy=np.stack([z,z+1.],2))
        q=A.action(z[0],{B.PLANS[0]:dict(raw=z),B.PLANS[1]:dict(raw=z+1.)},policy)
        self.assertAlmostEqual(q["risk"],.25)
        self.assertAlmostEqual(q["match"],.75)

    def test_scores(self):
        def job():
            join=layout()
            with tempfile.TemporaryDirectory()as t,contextlib.redirect_stdout(io.StringIO()):
                out=Path(t)
                result=S.material(join,out,25)
                repl=T.restore(out/"risk",B.NOMINEES[0],25)
                self.assertEqual(repl,result)
                for tab in ("thresholds","bins","value","signal","acquisition","rankings",
                            "conditions","phase","scale","lag","macro","scenarios"):
                    self.assertGreater((out/(tab+".csv")).stat().st_size,40)
                self.assertIn("both/Forced",result["tests"])
        simulated(job)
