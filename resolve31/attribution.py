"""Factor the development regression into optimizer horizon, data and reader."""
import torch
import numpy as np
from . import pilot as P,extended as E,walls as W,learn,check as K
from escape30 import stage,curriculum
from inverse29 import routed
from continuum25 import intake as I


def curriculum_rows(folder,archive,key):
    if key=="earlier":
        with np.load(archive)as q:
            src=[torch.as_tensor(q["study_"+k+"_"+P.MODE],device="cuda").repeat(4,1,1)
                 for k in I.FAMILIES]
        return routed.mix(src,P.MODE,8192)
    data=P.fitting(archive,folder)
    guide=E.carrier.generate(P.MODE,4096,"cuda",3150101)
    rot,=E.records(folder,"cross31")
    box,=E.records(folder,"train3d31")
    learn.diversify(data,guide,rot,box)
    if key=="sparse":
        # Restore 3/4 of each empirical training stream. Match the
        # proportion in the earlier training set using the same indices.
        with np.load(archive) as q:
            for k,t in zip(I.FAMILIES,data):
                s=torch.as_tensor(q["study_"+k+"_"+P.MODE],device="cuda").repeat(4,1,1)
                # Cycle the offsets, preserving each kind of support
                # in a thinned interleave rather than aliasing stride 4.
                index=torch.arange(len(t)//4,device=t.device)
                take=4*index+((index//4)%4)
                s[::4]=t[take]
                t.copy_(s)
    else:assert key=="full"
    return data


@torch.no_grad()
def evaluate(folder,k,where,s,name,x,y,g):
    v=folder/where/f"{s}_{k}.pt"
    a,b=torch.load(v,map_location="cpu",weights_only=True)
    net=P.restore(folder/where,s,k)
    with curriculum.exact():
        r=stage.fields(net,x)[2][0]
        print("effect",name,k,s,a["fixed"],a["draw"][:14],K.summary(r,y,g),
              float(K.summary(r[g>=15],y[g>=15],g[g>=15]*0)[0]),flush=True)


def study(folder,archive,choices,seeds=(317117,),prefix=False):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    with curriculum.exact():
        x,y=[],[]
        grid=[]
        for j,key in enumerate(("evaluate","trials","released")):
            v,t=E.records(E.X.key(folder),key,("x","y"))
            x.append(v)
            y.append(t)
            grid.append(E.groups(folder,key)+5*j)
        x,y,g=map(torch.cat,(x,y,grid))
        g[g==15]+=torch.arange(384,device="cuda")%4
    for revision,steps,models in choices:
        dest=revision if steps==8192 else revision+str(steps)
        if prefix:
            assert steps==8192
            dest=revision+"prefix"
        (folder/dest).mkdir(exist_ok=True)
        with curriculum.exact():
            data=curriculum_rows(folder,archive,revision)
        for seed in seeds:
            for k in models:
                path=folder/dest/f"{seed}_{k}.pt"
                if not path.exists():
                    net,r,w=learn.fit(k,seed,data,fixed=steps,batch=20,
                                      maximum=32768 if prefix else steps*2,limit=22.,quantum=128)
                    with path.with_suffix(".part").open("wb")as fp:
                        torch.save((r,w["fixed"]),fp)
                    path.with_suffix(".part").replace(path)
                    del net,r,w
                if prefix:
                    from continuum25 import practice
                    import hashlib
                    old=torch.load(folder/(revision+"16384")/path.name,map_location="cpu",weights_only=True)[0]
                    sample=practice.sampler(data,32768,20,seed*7+6,"cuda")
                    sha=lambda n:hashlib.sha256(sample[:n].cpu().numpy().tobytes()).hexdigest()
                    assert old["draw"]==sha(16384)
                    assert torch.load(path,map_location="cpu",weights_only=True)[0]["draw"]==sha(8192)
                    print("prefix",k,sha(8192),sha(16384),flush=True)
                evaluate(folder,k,dest,seed,revision,x,y,g)
        del data
