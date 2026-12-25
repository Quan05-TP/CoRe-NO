"""Test depth transport on simulated and already released development inputs."""
import torch
from escape30 import stage,curriculum
from . import pilot as P,walls as W,explore as E,validation as V,transfer as U
from . import score,staging as S,audit
from continuum25 import calibrate as C
from inverse29.stage import subset


@torch.no_grad()
def check(net,lib,v,t,q):
    # Include each source, with a tail shorter than a scoring block.
    i=torch.linspace(0,len(v)-1,473,device=v.device).round().long()
    p,_,detail,other=S.resolve(net,v[i],subset(q,i),lib,U.MODE,True)
    fields=dict(deep=C.core(p),detail=detail,book=lib[1],
                **dict(zip(("z","w","frame","step"),other)))
    fields={k:v.cpu().numpy()for k,v in fields.items()}
    err=audit.check_projection(fields)
    import numpy as np
    class Size:
        N=len(i)
        RESTORE=np.arange(len(i))
    result=score.witness(fields,t[i].double().cpu().numpy(),layout=Size)
    assert result.shape==(len(i),13) and np.isfinite(result).all()
    print("check",len(i),err,result[:,12].mean(),flush=True)


@torch.no_grad()
def evaluate(folder,keys,seeds=P.SEEDS,verify=False):
    torch.set_num_threads(1)
    with curriculum.exact():
        (x,y,h),cal,(v,t,q),grid=E.examples(folder)
        for key in keys:
            for seed in seeds:
                net=P.restore(folder/"plates",seed,key)
                f=stage.fields(net,x)[2]
                raw,scores,g=stage.fields(net,v)
                lib=U.fit(f,h,y,U.MODE)
                if verify:check(net,lib,v,t,q)
                z=U.run(g,q,lib)[0]
                print("full","plates",key,seed,E.summary(grid,z,t),flush=True)
                print("net","plates",key,seed,E.summary(grid,g[0],t),flush=True)
                print("diag","plates",key,seed,V.diagnostic(net,cal,lib,z,g,raw,scores,v,q,t,U.MODE),flush=True)


def fit(folder,archive,keys,seeds=P.SEEDS,verify=False):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    for k in keys:
        W.train(folder,archive,"plates",seeds=seeds,k=k)
        evaluate(folder,[k],seeds,verify)
