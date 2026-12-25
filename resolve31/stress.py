"""Stress controls for operator support, transport and finite resolution."""
from . import twins,dispersion as D,plan as A
import math
import numpy as np
import torch
from threadpoolctl import threadpool_limits


def trials(keys,radius=20.):
    # Different drift directions, speed scalings, spectra and aperture.
    for i,(law,speed,kappa,angle)in enumerate(keys):
        for width in (2,4,6,8):
            seed=i*27+width+311703
            u,v=D.grid(A.MODE)
            e=(law,width,radius,speed*np.cos(angle),speed*np.sin(angle),kappa)
            H,B=D.matrix(u,v,e)
            rng=np.random.default_rng(seed)
            coef=rng.standard_normal((64,H.shape[1]))
            z=coef@H.T
            x=z+rng.normal(size=(64,1))*.36
            y=coef@B.T
            for noise in (0.,.012,.05):
                a=x+noise*rng.normal(size=x.shape)
                yield (law,i,width,noise),a.astype("f4"),y


def unseen(radius=20.):
    return trials((("wave",.853,0.,0.),("wave",1.421,0.,0.),
                ("drift",.679,.024,.692),("drift",1.182,.048,-1.84)),radius)


def evaluate(lib,collection):
    x=np.concatenate([a for _,a,_ in collection])
    value=D.evaluate(torch.tensor(x,device=lib[0].device),lib).cpu().numpy()
    for (tag,u,y),v in zip(collection,np.split(value,len(collection))):
        assert len(v)==len(y)==len(u)
        p=v[:,:16]
        yield tag,p,y,v[:,16:]


def score(p,y,z):
    ref=twins.rms(y)
    er=twins.rms(p-y)
    gain=100.*(1.-er.mean()/ref.mean())
    return [gain,(er<ref).mean(),*z.mean(0)]


def params(n_angles=32):
    for radius in (2,4,6,9):
        for L in (20.,):
            for velocity in np.geomspace(.24,2.7,37):
                yield "wave",radius,L,velocity,0.,0.
            for velocity in np.geomspace(.18,1.61,10):
                for angle in np.arange(n_angles)*(2*math.pi/n_angles):
                    for diffuse in (.014,.052):
                        yield "drift",radius,L,velocity*math.cos(angle),velocity*math.sin(angle),diffuse


def snapshot(rows):
    for law in ("wave","drift"):
        for noise in (0.,.05):
            view=np.array([score(p,y,z)for (k,i,w,n),p,y,z in rows if k==law and n==noise])
            assert len(view)==8
            print(law,noise,view[:,0].reshape(2,4).mean(0).round(2).tolist(),
                  view.mean(0)[1:5].round(2).tolist(),flush=True)


def check():
    torch.set_num_threads(1)
    with threadpool_limits(1):
        for keys,noise in ((None,.017),(tuple(params(24)),.017),(tuple(params(24)),.045),
                           (tuple(params(24)),.08)):
            lib=D.bank(A.MODE,"cuda",noise=noise,select=keys)
            print("set",noise,len(lib[2]),flush=True)
            rows=list(evaluate(lib,list(unseen())))
            snapshot(rows)
            del lib


FIELDS=("setting","length","proposals","assumedNoise","law","generator","width",
        "noise","skill","win","explained","cantelli","flankResidual","within",
        "between","evidence","waveMass","concentration","strength","minPower")


def sweep(path,device="cuda"):
    import csv
    torch.set_num_threads(1)
    rows=[]
    with threadpool_limits(1):
        for j,(keys,noise) in enumerate(((None,.017),(tuple(params(24)),.017),
                (tuple(params(24)),.045),(tuple(params(24)),.08))):
            lib=D.bank(A.MODE,device,noise=noise,select=keys)
            for radius in (20.,22.6):
                v=list(evaluate(lib,list(unseen(radius))))
                snapshot(v)
                for tag,p,y,z in v:
                    rows.append((j,radius,len(lib[2]),noise,*tag,*score(p,y,z)))
            del lib
    assert len(rows)==384 and all(len(v)==len(FIELDS) for v in rows)
    with path.open("w",newline="",encoding="ascii") as f:
        w=csv.writer(f,lineterminator="\n")
        w.writerow(FIELDS)
        w.writerows(rows)


if __name__=="__main__":
    import sys
    from pathlib import Path
    sweep(Path(sys.argv[1]))
