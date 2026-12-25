"""All models pay the same exposure per sampled training update.

A second member of a training block is never an inference input. Check
and Cal use independent simulations. The released H29 is listed in
a different function and cannot contribute to the shared policy data.
"""
import numpy as np
import torch
from aperture32 import data as D
from relay34 import study as S


def make(new,folder,root,older,device="cuda",tiny=False):
    if tiny:
        g=torch.Generator(device=device).manual_seed(49286)
        return [torch.randn(400,4,235,generator=g,device=device)*.038+v
                for v in (0.,0.,.42)]
    a,b,c=S.data(folder,root,older,device)
    def load(k):
        with np.load(new/(k+"Study.npz"))as s:
            return torch.as_tensor(s["values"],device=device)
    x=load("Room")
    y=load("Cross")
    # Retain all old exterior simulations, repeat every new fluid
    # realization via two different views and clocks. All networks
    # see the very same order. Randomly interleave in whole blocks.
    b=torch.cat((b,x))
    c=torch.cat((c,y))
    g=torch.Generator(device="cpu").manual_seed(3503329)
    result=[]
    for v in (a,b,c):
        order=torch.randperm(len(v),generator=g).to(device)
        result.append(v.index_select(0,order))
    assert [len(z)for z in result]==[118784,98304,104448]
    assert all(torch.isfinite(v).all()and v.shape[1:]==(4,235)for v in result)
    return result


def panel(f,s,k):
    with np.load(f/(k+s+".npz"),allow_pickle=False)as z:
        a=z["values"]
        if k=="Room":
            for i in range(6):
                b=a[z["shift"]==i]
                yield k+str(i),b.reshape(-1,235),np.repeat(np.arange(len(b)),4)
        elif k=="Cross":
            a=a.reshape(-1,3,2,2,8,235)
            assert len(a)==128
            for j,w in enumerate(z["widths"]):
                for g,d in enumerate(z["gaps"]):
                    for t,name in enumerate(("H","V")):
                        q=a[:,g,j,t]
                        yield f"Cross{name}{w}g{d}",q.reshape(-1,235),np.repeat(np.arange(len(q)),8)
        else:
            yield k,a.reshape(-1,235),np.repeat(np.arange(len(a)),4)


def synthetic(new,folder,root,older,split):
    assert split in ("Cal","Check")
    for k in S.CASES+("Room","Cross"):
        for title,v,g in panel(new if k in ("Room","Cross")else folder,split,k):
            yield title,(v[:,:75],v[:,75:]),g
    for k in ("Layer","Gauss","Shot","flow"):
        with np.load(older/(k+split+".npz"))as z:
            v=z["values"]
            if k=="flow":
                for j,d in enumerate(z["gaps"]):
                    for t,name in enumerate(("H","V")):
                        q=v[:,j,:,t].reshape(-1,493)
                        yield f"Old{name}g{d}",(q[:,D.FIXED],q[:,333:]),np.repeat(np.arange(len(v)),v.shape[2])
            else:
                q=v.reshape(-1,493)
                x,y=q[:,D.FIXED],q[:,333:]
                if k=="Shot":
                    # Convert units independently, never across queries.
                    a=np.std(x[:,4:16],axis=1,ddof=1)
                    scale=(.03/np.maximum(a,.02))[:,None]
                    x,y=x*scale,y*scale
                yield "Old"+k,(x,y),np.repeat(np.arange(len(v)),4)


def released(root):
    with np.load(root/"releasedstrip.npz",allow_pickle=False)as z:
        x,y=z["x"],z["y"]
    assert x.shape==(2208,75)and y.shape==(2208,160)
    yield from D.reports((x,y))


def lists(args,split):
    rows=list(synthetic(*args,split))
    for k,(x,y),g in rows:
        assert x.shape==(len(g),75)and y.shape==(len(g),160)
        assert x.dtype==y.dtype==np.float32 and np.isfinite(x).all()and np.isfinite(y).all()
    return rows


def select(rows,n=768):
    labels=[]
    a=[]
    for j,(k,(x,y),g)in enumerate(rows):
        ix=np.linspace(0,len(x)-1,min(len(x),n)).round().astype(int)
        a.append((x[ix],y[ix],g[ix]))
        labels.extend([j]*len(ix))
    return ([k for k,v,g in rows],np.asarray(labels),*(np.concatenate(v)for v in zip(*a)))
