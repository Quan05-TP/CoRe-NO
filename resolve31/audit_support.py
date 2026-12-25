"""Exterior conditional comparisons on simulated alternative spectra.

This module is for mechanism diagnosis. The two controls have different
construction cost. No H30 or H31 label or input is needed.
"""
from pathlib import Path
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from . import dispersion as D,evidence as E,stress as Z,twins as T
from . import staging as S,transfer as U,pilot as P,development as X,explore
from escape30 import curriculum,laws,stage


def random_coefficients(seed,blocks,states):
    rng=np.random.default_rng(seed)
    u,v=D.grid(E.A.MODE)
    x,y,types=[],[],[]
    for j in range(blocks):
        a=rng.uniform(-np.pi,np.pi)
        L=rng.uniform(17.,26.)
        rad=int(rng.choice((2,3,4,5,6,7,8,9)))
        noise=10**rng.uniform(-3.,-.83)
        def log(lo,hi):return np.exp(rng.uniform(np.log(lo),np.log(hi)))
        if j%2:
            key=("wave",rad,L,log(.21,2.8),0.,0.)
        else:
            speed=log(.18,1.67)
            key=("drift",rad,L,speed*np.cos(a),speed*np.sin(a),log(.008,.08))
        h,b=D.matrix(u,v,key)
        c=rng.normal(size=(states,h.shape[1]))
        q=c@h.T
        x.append(q+noise*rng.normal(size=q.shape)+rng.normal(size=(states,1)))
        y.append(c@b.T)
        types.extend([j%2]*states)
    return np.vstack(x).astype("f4"),np.vstack(y),np.array(types)


def problems():
    yield "prior",random_coefficients(3311145,576,12)
    yield "repeat",random_coefficients(3311193,128,8)
    for j,L in enumerate((20.,22.6)):
        rows=list(Z.unseen(L))
        x=np.vstack([x for _,x,_ in rows])
        y=np.vstack([y for _,_,y in rows])
        group=np.repeat(np.arange(len(rows)),64)
        yield "off"+str(j),(x,y,group)
    rows=list(T.suites())
    x=np.vstack([x for x,*_ in rows])
    y=np.vstack([y for x,m,y,z in rows])
    yield "twins",(x,y,np.repeat(np.arange(len(rows)),64))


def save(path,**values):
    assert all(np.isfinite(z).all() for z in values.values())
    with path.with_suffix(".part").open("wb")as f:np.savez(f,**values)
    path.with_suffix(".part").replace(path)


def compare(folder,dest):
    dest.mkdir(exist_ok=True,parents=True)
    for key,(x,y,g)in problems():
        save(dest/("truth"+key+".npz"),x=x,y=y,grid=g)
    keys=("prior","repeat","off0","off1","twins","cal","dev")
    (x,y,h),(a,b,r),(v,t,q),labels=explore.examples(folder)
    for key,u,z,tag in (("cal",a,b,torch.zeros_like(b[:,0])),("dev",v,t,labels)):
        save(dest/("truth"+key+".npz"),x=u.cpu().numpy(),y=z.cpu().numpy(),
             grid=tag.cpu().numpy())
    special=keys[:-2]
    inputs={k:torch.as_tensor(np.load(dest/("truth"+k+".npz"))["x"],device="cuda")for k in keys}
    lib=D.bank(E.A.MODE,"cuda",noise=.08,select=tuple(Z.params(24)))
    for key,w in inputs.items():
        path=dest/("dense"+key+".npz")
        if not path.exists():
            out=D.evaluate(w,lib).cpu().numpy()
            save(path,output=out)
    del lib
    with np.load(folder/"decisions"/"memory.npz")as f:m,s=E.systems(E.source(f["x"]))
    for key,w in inputs.items():
        path=dest/("bayes"+key+".npy")
        if not path.exists():
            val=E.evaluate(w,m,s).cpu().numpy()
            assert np.isfinite(val).all()
            np.save(path,val)
    del m
    print("evidence complete",flush=True)
    raw=laws.make(E.A.MODE,"cuda",samples=(65536,32768),cheap=True)
    bank=raw,S.atlas.prepare(*X.read(folder,"memory")),S.carrier.init(E.A.MODE,"cuda"),explore.dictionary(folder)
    context={"cal":r,"dev":q}
    for k in special:
        context[k]=S.context(inputs[k],bank)
        print("context",k,len(inputs[k]),flush=True)
    for seed in P.SEEDS:
        net=P.restore(folder/"plates",seed,"March")
        lib=U.fit(stage.fields(net,x)[2],h,y,U.MODE)
        for key in keys:
            fields=stage.fields(net,inputs[key])[2]
            p,_,_,_,diag,mass=U.run(fields,context[key],lib,U.MODE)
            d=torch.cat([diag,mass],1)
            save(dest/("local"+key+str(seed)+".npz"),p=p.cpu().numpy(),
                         direct=fields[0].cpu().numpy(),d=d.cpu().numpy())
        print("predictions",seed,flush=True)


def run(folder,dest):
    torch.set_num_threads(1)
    with threadpool_limits(1),curriculum.exact(),torch.no_grad():
        compare(folder,dest)
