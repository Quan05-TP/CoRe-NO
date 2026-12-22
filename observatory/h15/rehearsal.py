"""Rehearse the score computation from synthetic labels and risk matrices only.

This does not simulate the archive integrity checks. It calls the scoring
functions on generated arrays with the same provenance and shape structure.
No public dataset, prediction, or training receipt is opened.
"""
import numpy as np,torch,sys,tempfile,json,io
from pathlib import Path
from unittest.mock import patch
from . import protocol as P,panels_score as ps,contest,score,scores_diagnostics as sd
from .ranges import write

def generate(seed):
    rng=np.random.default_rng(seed)
    def f(*d):return rng.standard_normal(d).astype("f4")
    join=dict(response=f(769,16),windows=f(673,7,16),group=np.arange(769),root=Path("no_path"),
              block=np.r_[np.repeat([50,51],200),np.repeat(np.arange(7),20),np.repeat(np.arange(7),19),
                        np.repeat(np.arange(80,83),32)],
              inv=np.r_[rng.permutation(673),673+rng.permutation(96)],
              initial=np.r_[np.arange(400),np.tile(np.arange(400,420),7),np.tile(np.arange(420,439),7),
                            np.arange(439,535)],inputs={k:f(769,75)for k in P.PLANS})
    join["subsets"]=dict(Pressure=np.arange(400),Thermal=np.arange(540,673),Inclusions=np.arange(200),
                      Discontinuous=np.arange(200,400),AllThermal=np.arange(400,673),
                      Official=np.arange(400,540),Maze=np.arange(673,769))
    def doc(p):
        if "policy"in str(p):
            return dict(design_training_means=f(6 if "channel"in str(p)else 2))
        return dict(cal_rate=rng.random(16))
    def read(p):
        if p.parent.name=="temporal":
            if p.stem.startswith("actions"):return {"action":rng.integers(0,2,size=4711)}
            if p.stem.startswith("trace"):return {k:f(4711,16)for k in ("Trace","TraceJ0")}
            return {"raw":f(4711,16)}
        if p.parent.name=="policy":
            k,n=(6,673)if "channel" in str(p)else(2,769)
            v=f(n,k)
            return dict(action=v.argmax(-1),value=v,proxy=f(n,k,16))
        if p.parent.name=="classical":
            arm=p.stem.split("_")[-1]
            if arm=="Support":return {name:f(769,16)for name in P.CLOSED if name.startswith("Support")}
            return {arm:f(769,16)*(arm!="Hold")}
        return dict(raw=f(769,16),early=f(769,16),corrected=f(769,16),
                    prob=rng.random((769,16)),scale=abs(f(769,16)))
    return join,doc,read

def run(reps):
    torch.set_num_threads(1)
    join,doc,read=generate(189)
    with patch.object(ps,"read",read),patch.object(sd,"read",read),patch.object(ps.seal,"doc",doc):
        ranking=contest.short(join,reps)
        output=sd.full(join)
        with tempfile.TemporaryDirectory()as name:
            p=Path(name)
            score.tables(p,ranking,output,{k:[{"placeholder":0}]for k in ("neural","analytic","policy")})
            write(p/"diagnostics.json",output)
            write(p/"summary.json",score.verdict(ranking))
            write(p/"tournament.json",ranking)
            assert len(output["motion"])==252
            assert len(ranking["details"])==14
            print("Rehearsal only",len(list(p.iterdir())),"files",sum(t.stat().st_size for t in p.iterdir()))

if __name__=="__main__":run(int(sys.argv[1])if len(sys.argv)>1 else 128)
