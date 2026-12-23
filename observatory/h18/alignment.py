"""Diagnostics for linked training. Matched-seed historical repetitions.

The held-out query set and curator-side answer folders are never opened.
"""
import sys,json,time
from pathlib import Path
import torch
from . import scout,trial,losses,optim,advance
from ..h15 import fit
from ..h15.source import norm,rms
from ..h17 import archive,matrix,sandbox

@torch.no_grad()
def quality(model,x,y):
    z,s=norm(x)
    p=fit.evaluate(model,z)*s
    base=rms(y).mean()
    def gain(v):return 100.*(1.-float(rms(v-y).mean()/base))
    h=rms(p).mean()/base
    dot=(p*y).sum()/p.square().sum().sqrt().clamp_min(1.e-12)/y.square().sum().sqrt()
    # A retrospective amplitude scan, diagnostic only.
    return {k:round(float(v),5)for k,v in dict(gain=gain(p),half=gain(.5*p),rms=h,cos=dot).items()}

def check(root,old,secs,seeds,arms):
    torch.set_num_threads(1)
    with torch.cuda.stream(torch.cuda.Stream()):
        for plan in matrix.PLANS:
            data=trial.expand(root,sandbox.parts(old,plan),plan)
            external=archive.load(old,plan)
            for seed in seeds:
                for label in arms:
                    name,_,version=label.partition("+")
                    fit.seedall(seed)
                    torch.cuda.empty_cache()
                    t=time.monotonic()
                    model=scout.make(plan,name,data).cuda()
                    dense=name.startswith(("Pencil.","Advance.","Triad.","Direct.","Path.","Flow.","Refract.","Relay.","Opening.","Adapted."))
                    rows=losses.dense_rows(data,2)if dense else data["fit"]
                    def obj(m,z,y):return losses.learn(m,z,y,64,64,version or "Aligned")
                    r,_,_=optim.train(model,rows,data["dev"],seed,label,cap=secs,base=fit.elapsed(t),
                        batch=320,limit=100000,formal=True,anneal=True,warm_lr=.00135,fixed_steps=512,
                        npaired=2,objective=obj if dense else None)
                    scores={k:quality(model,*v)for k,v in external.items()}
                    print(json.dumps(dict(plan=plan,model=label,seed=seed,steps=r["steps"],
                            chosen=r["chosen"],dev=r["dev"],panels=scores)),flush=True)
                    del model,rows
if __name__=="__main__":check(Path(sys.argv[1]),Path(sys.argv[2]),float(sys.argv[3]),
                                list(map(int,sys.argv[4].split(","))),sys.argv[5:])
