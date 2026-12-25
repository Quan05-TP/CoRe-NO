"""Matched training and retrospective diagnostics for diverse sources."""
from pathlib import Path
import torch
import numpy as np
from . import atlas,carrier,convection,crossflow,pilot as P,learn,development as X,check as K
from escape30 import curriculum,stage,laws
from inverse29.stage import subset,joined
from continuum25 import intake as I

def records(folder,name,keys=("t",)):
    with np.load(folder/(name+".npz"))as q:
        return tuple(torch.as_tensor(q[k],device="cuda")for k in keys)


def study(archive,folder,models,seeds):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    dest=folder/"full"
    dest.mkdir(exist_ok=True)
    with curriculum.exact():
        data=P.fitting(archive,folder)
        optical=carrier.generate(P.MODE,4096,"cuda",3150101)
        rot,=records(folder,"cross31")
        box,=records(folder,"train3d31")
        learn.diversify(data,optical,rot,box)
    for s in seeds:
        for k in models:
            path=dest/f"{s}_{k}.pt"
            if not path.exists():
                net,r,w=learn.fit(k,s,data,fixed=8192,batch=20,maximum=16384,
                                    limit=22.,quantum=128)
                print("trained",s,k,r["used"],flush=True)
                with path.with_suffix(".part").open("wb")as fp:
                    torch.save((r,w["fixed"]),fp)
                path.with_suffix(".part").replace(path)
                del net,r,w
            with torch.no_grad(),curriculum.exact():
                net=P.restore(dest,s,k)
                for name in ("evaluate","released","trials"):
                    root=X.key(folder)
                    with np.load(root/(name+".npz"))as f:
                        x,y=map(lambda t:torch.as_tensor(f[t],device="cuda"),("x","y"))
                    p=stage.fields(net,x)[2][0]
                    grouping=groups(folder,name)
                    print("skill",name,k,s,K.summary(p,y,grouping),flush=True)
                del net


def groups(folder,name):
    if name=="released":
        from .historical import arrays
        return arrays()
    if name=="evaluate":return X.read(folder,"question")[0]
    if name=="trials":return records(X.key(folder),"masks",("groups",))[0]
    raise ValueError(name)


def rows(t):
    return t[:,:75].contiguous(),t[:,75+I.CORE].contiguous()


def integrate(folder):
    # Never use the sealed public cases in a source fit. All
    # scored historical labels are separated under released.
    root=X.key(folder)
    hot,face=records(folder,"test3d31",("t","m"))
    guide=carrier.generate(P.MODE,512,"cuda",3188860).flatten(0,1)
    flow=crossflow.generate(P.MODE,512,"cuda",3188861).flatten(0,1)
    extra=atlas.oscillator(512,"cuda",3188862)
    x,y=rows(torch.cat((hot.flatten(0,1),guide,flow)))
    X.write(root/"trials.npz",x=torch.cat((x,extra[:,:75])),y=torch.cat((y,extra[:,75:])))
    bins=torch.cat([face.long().repeat_interleave(4),
                    torch.arange(2,5,device="cuda").repeat_interleave(
                        torch.tensor([2048,2048,512],device="cuda"))])
    X.write(root/"masks.npz",groups=bins)
    data=[records(folder,"risk3d31")[0],
        carrier.generate(P.MODE,1536,"cuda",3166811),
        crossflow.generate(P.MODE,1536,"cuda",3166812)]
    def single(a):
        j=torch.arange(len(a),device="cuda")
        return a[j,j%4]
    a,b=rows(torch.cat([single(t)for t in data]))
    z=atlas.oscillator(512,"cuda",3166813)
    X.write(root/"more.npz",x=torch.cat([a,z[:,:75]]),y=torch.cat([b,z[:,75:]]))


@torch.no_grad()
def prepare(folder):
    torch.set_num_threads(1)
    root=X.key(folder)
    with curriculum.exact():
        integrate(folder)
        print("generated",flush=True)
        spec=carrier.init(P.MODE,"cuda")
        lib=atlas.prepare(*X.read(folder,"memory"))
        for key in ("evaluate","fit","cal","released","more","trials"):
            with np.load(root/(key+".npz"))as f:
                x=torch.as_tensor(f["x"],device="cuda")
            path=root/(key+"_carrier.npz")
            if not path.exists():
                X.write(path,carrier=carrier.collect(x,spec))
            path=root/(key+"_numeric.npz")
            if not path.exists():
                X.write(path,action=atlas.collect(x,lib))
            print("numerical",key,flush=True)
        del lib,spec
        torch.cuda.empty_cache()
        bank=laws.make(P.MODE,"cuda",samples=(65536,32768),cheap=True)
        for key in ("more","trials"):
            with np.load(root/(key+".npz"))as f:
                x=torch.as_tensor(f["x"],device="cuda")
            path=root/(key+"_physical.npz")
            if not path.exists():
                X.write(path,**{str(i):v for i,v in enumerate(laws.context(x,bank,batch=32))})
            print("features",key,flush=True)


def load(folder,name):
    x,y,h=K.read(folder,name)
    guide,=records(X.key(folder),name+"_carrier",("carrier",))
    return x,y,(*h,guide)


def data(folder):
    def datasets(keys):
        x,y,h=zip(*(load(folder,key)for key in keys))
        return torch.cat(x),torch.cat(y),joined(h)
    fit=datasets(("fit","more"))
    cal=load(folder,"cal")
    test=datasets(("evaluate","trials","released"))
    labels=torch.cat([groups(folder,"evaluate"),groups(folder,"trials")+5,groups(folder,"released")+10])
    return fit,cal,test,labels
