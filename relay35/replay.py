"""Retrospective audit on historical releases. Never use unreleased targets."""
from pathlib import Path
import numpy as np
import torch
from aperture32 import gaussian as G
from escape30 import custody as C
from . import study as T, guard, source as S


def archive(root,cache):
    for f in ("return.json","report/manifest.json"):
        assert (Path("escape30")/f).is_file()
    if not cache.is_file():
        x,rx=C.blocks(root/"records","observed")
        y,ry=C.blocks(root/"records","sealed")
        assert rx==ry and x.shape==(2046,75) and y.shape==(2046,160)
        np.savez(cache,x=x,y=y)
    with np.load(cache,allow_pickle=False)as z:
        return z["x"],z["y"]


def load(folder,name,seed):
    d=torch.load(folder/(name+"_"+str(seed)+".pt"),map_location="cpu",weights_only=False)
    assert d["meta"]["seed"]==seed and d["meta"]["model"]==name
    net=T.create(name,None)[0].eval()
    for k,v in d["states"].items():
        net.load_state_dict(v,strict=True)
        yield k,net


def compare(work,root,foldermodels,dest,seed=T.SEEDS[0]):
    torch.set_num_threads(1)
    x,y=archive(root,work/"archive30.npz")
    rows=[]
    for folder,a in foldermodels:
        for b,net in load(work/folder,a,seed):
            for tag,xx,d in (("native",x,1.),("unit",*guard.units(x))):
                v=T.S.read(net,xx,device="cpu")*d
                for k,ix in C.A.CUT.items():
                    take=S.D.I.CORE
                    rows.append(dict(model=a,budget=b,units=tag,panel=k,
                                     **G.stats(y[ix][:,take],v[ix][:,take])))
                if tag=="native":
                    print(a,b,*[round(v["skill"],2)for v in rows[-8:]],flush=True)
    G.save(dest,rows)


def released(args,root):
    yield from ((k,x,y)for k,(x,y),g in S.released(args[2]))
    x,y=archive(root,args[0]/"archive30.npz")
    for name,ix in C.A.CUT.items():
        yield "H30"+name,x[ix],y[ix]


def earlier():
    names=("TravelTrim","TravelBig","Cues","Transport","Travel","NoVector","March",
           "Regress","JetOnly","TravelFree","NativeWide","JetTime")
    return [("jets"if name in T.jets.PILOT else "expanded",name)for name in names]
