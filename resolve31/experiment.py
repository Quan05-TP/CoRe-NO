"""Local-only development of action-space risk estimators."""
from . import check as K,development as X,pilot as P,conditional as U
from escape30 import stage as S,curriculum
from inverse29.stage import joined,subset
import torch
import time


def source(folder,key,seed,dataset="evaluate"):
    model=P.restore(folder,seed,key)
    def make(name):
        x,y,parts=K.read(folder,name)
        return S.fields(model,x)[2],parts,y
    return make("fit"),make(dataset)


def action(case,style,config,batch=384,witness=False):
    (f,h,y),(q,v,answer)=case
    ref=U.fit(f,h,y,style)
    def work(j):
        idx=slice(j,j+batch)
        return U.resolve(subset(q,idx),subset(v,idx),ref,style,witness,**config)
    return joined(work(j)for j in range(0,len(answer),batch))


@torch.no_grad()
def test(folder,styles=("Model",),keys=("DynamicCouple",),seeds=P.SEEDS[:1],extra=False,dataset="evaluate"):
    torch.set_num_threads(1)
    with curriculum.exact():
        group,band,run=X.read(folder,"question")
        if dataset!="evaluate":
            group=torch.repeat_interleave(torch.arange(10,device="cuda"),
                   torch.tensor([192]*3+[256]*4+[1536,512,1024],device="cuda"))
        for key in keys:
            for seed in seeds:
                case=source(folder,key,seed,dataset)
                q,v,answer=case[1]
                print(key,seed,"Raw",K.summary(q[0],answer,group),flush=True)
                for entry in styles:
                    style,config=(entry,{}) if isinstance(entry,str)else entry
                    now=time.perf_counter()
                    a,b,c,d,diag,mass=action(case,style,config)
                    assert torch.isfinite(a).all() and torch.isfinite(diag).all()
                    print(key,seed,style,config,K.summary(a,answer,group),"t",round(time.perf_counter()-now,2),flush=True)
                    if extra and dataset=="evaluate":
                        print("band",K.summary(a[group<2],answer[group<2],group[group<2]*10+band[group<2]))
                        print("gain",K.summary(a,answer,group,"gain"),"amplitude",K.summary(a,answer,group,"magnitude"))
                        for i in range(5):
                            k=group==i
                            print("diag",i,diag[k].mean(0).cpu().numpy().round(4).tolist(),mass[k].mean(0).cpu().numpy().round(3).tolist(),flush=True)
