"""Single public pilot and a deterministic slice of simulation checks."""
import torch
from . import explore as B,extended as E,pilot_transfer as U,subspace as D,pilot as P
from inverse29.stage import subset
from escape30 import stage,curriculum
from .validation import diagnostic


@torch.no_grad()
def run(folder,models,variants=None,calibrate=False,thin=True):
    if variants is None:variants=("Adaptive","RayPath")+D.EXPERIMENTS
    torch.set_num_threads(1)
    with curriculum.exact():
        (x,y,h),cal,(v,t,q),grid=B.examples(folder)
        if thin:
            # Keep all public historical cases and acoustic pilots.
            # A stride coprime to four rotates across simulation views.
            i=torch.arange(len(v),device=v.device)
            sample=((grid>=10)&(grid<19))|((grid<2))|((i%31)==0)
            v,t,q,grid=v[sample],t[sample],subset(q,sample),grid[sample]
        print("data",len(v),torch.bincount(grid.long()).tolist(),flush=True)
        for mode,seed,model in models:
            net=P.restore(folder/mode,seed,model)
            f=stage.fields(net,x)[2]
            raw,score,g=stage.fields(net,v)
            for which in variants:
                lib=U.fit(f,h,y,which)
                pred,_,_,_,d,u=U.run(g,q,lib,which)
                assert torch.isfinite(pred).all()
                print("contrast",mode,seed,model,which,B.summary(grid,pred,t),flush=True)
                if calibrate:
                    b=diagnostic(net,cal,lib,pred,g,raw,score,v,q,t,which)
                    print("brier",mode,seed,model,which,b,flush=True)
