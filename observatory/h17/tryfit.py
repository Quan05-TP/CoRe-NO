"""Low-cost development on numerical subsets, including controls. No blind panels."""
from pathlib import Path
import sys,time
import torch,numpy as np
from . import archive,sandbox,propagation
from .cohort import PLANS
from ..h16 import blind_protocol as base
from ..h15 import reader,fit,innovation
from ..h15.source import norm,rms

def network(name,kind,data):
    if kind.startswith("Path."):
        p=kind.split(".")[1]
        return propagation.Path(reader.geometry(name),innovation.products(data["fit"]),
                                reader.group(name),p)
    if kind.startswith("Refract."):
        from . import refract
        return refract.build(name,kind.split(".")[1],data)
    if kind.startswith("Flow."):
        from . import ascent
        return ascent.build(name,kind.split(".")[1],data)
    return base.network(name,kind,data)

def trial(root,layout,methods,cap=15.,n=320):
    torch.set_num_threads(1)
    with torch.cuda.stream(torch.cuda.Stream()):
        data=sandbox.parts(root,layout)
        dev=archive.load(root,layout)
        print("samples",sum(len(x)for x,y in data["fit"]),layout,flush=True)
        for kind in methods:
            fit.seedall(15973)
            torch.cuda.empty_cache()
            start=time.monotonic()
            m=network(layout,kind,data).cuda()
            r,w,c=fit.train(m,data["fit"],data["dev"],15973,kind,base=fit.elapsed(start),cap=cap,
                          batch=n,limit=100000,formal=True,warm_lr=.00135,fixed_steps=512,anneal=True)
            with torch.no_grad():
                def measure(x,y):
                    z,s=norm(x)
                    p=fit.evaluate(m,z)*s
                    return round(float(100-100*rms(y-p).mean()/rms(y).mean()),3)
                stats={k:measure(*q)for k,q in dev.items()}
            print(kind,r["steps"],r["chosen"],round(r["dev"],4),stats,flush=True)
            del m,r,w,c

if __name__=="__main__":
    for layout in PLANS:trial(Path(sys.argv[1]),layout,sys.argv[3:],float(sys.argv[2]))
