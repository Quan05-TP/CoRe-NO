"""Fast mechanism and identifiability checks on development cases only."""
import torch
import numpy as np
from . import extended as E,pilot_transfer as U,check as K,pilot as P,staging as S
from escape30 import stage,curriculum
from inverse29.stage import subset
from continuum25 import calibrate as C
from .plan import ALTERNATE

def assess(seed,name,style,p,y,label):
    assert torch.isfinite(p).all()
    skill=K.summary(p,y,label)
    print("estimate",seed,name,style,skill,flush=True)
    if style in ("Adaptive","NoNet","NoPhase","network","NoFlow","Square"):
        print("motion",seed,name,style,K.summary(p,y,label,"magnitude"),flush=True)


@torch.no_grad()
def study(folder,models,seeds,styles=("Adaptive",),extra=(),check=False):
    torch.set_num_threads(1)
    with curriculum.exact():
        fit,cal,test,labels=E.data(folder)
        x,y,h=fit
        v,t,q=test
        print("sizes",len(x),len(cal[0]),len(v),torch.bincount(labels.long()).tolist(),flush=True)
        for seed in seeds:
            for name in models:
                path=folder/"full"/f"{seed}_{name}.pt"
                if not path.exists():continue
                net=P.restore(folder/"full",seed,name)
                f=stage.fields(net,x)[2]
                raw,scores,g=stage.fields(net,v)
                assess(seed,name,"network",g[0],t,labels)
                for style,options,desc in [(a,{},a) for a in styles]+list(extra):
                    lib=U.fit(f,h,y,style)
                    p,b,period,ridge,d,m=U.run(g,q,lib,style,**options)
                    assess(seed,name,desc,p,t,labels)
                    if desc=="Adaptive" and check:
                        probs=diagnostic(net,cal,lib,p,g,raw,scores,v,q,t)
                        print("brier",seed,name,probs,flush=True)
                        from . import audit
                        j=torch.arange(0,len(t),61,device=t.device)
                        pred,_,detail,other=S.transform(net,raw[j],scores[j],subset(g,j),subset(q,j),lib,style,True)
                        fields=dict(deep=C.core(pred),detail=detail,book=lib[1],
                                    **dict(zip(("z","w","frame","step"),other)))
                        delta=audit.check_projection({k:a.cpu().numpy()for k,a in fields.items()})
                        print("witness",seed,name,delta,flush=True)
                del net


def diagnostic(net,cal,lib,p,g,raw,scores,v,q,t,style=U.MODE):
    a,b,r=cal
    u,logit,d,_=S.resolve(net,a,r,lib,style)
    model=S.calibrate(a,C.core(u),logit,b,d,r[0])
    _,_,detail,_=S.transform(net,raw,scores,g,q,lib,style)
    ph,ps,_,freq=S.chance(model,v,p,scores,detail,q[0])
    event=C.skill_event(p,t.double())
    def bs(val):return ((val-event)**2).mean(0).cpu().numpy().round(5).tolist()
    return [bs(i) for i in (ph,ps,freq,.5)]
