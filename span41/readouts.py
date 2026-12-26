"""Unperturbed current measurements. No future or central readout is returned."""
import numpy as np
import torch
from . import ambiguity as M,design as D,rolls


def locations(s):
    _,p,_=M.make(s,20,9,11)
    keep=torch.ones(75,dtype=torch.bool,device=p.device)
    keep[torch.where(p[:75,2]==0)[0][-8:]]=False
    now=p[107:,2]==0
    prefix=p[:75][keep]
    pos=torch.cat((p[:75][~keep],p[107:][now]))
    xyz=torch.cat((prefix,pos))
    assert xyz.shape==(355,3)
    assert (xyz[:,2]<=0).all() and (xyz[67:,2]==0).all()
    assert len(set(map(tuple,xyz.tolist())))==355
    assert ((xyz[:,:2]-9.5).abs().amax(1)>5).all()
    return xyz


def path(dest,key):
    return D.path(dest,key).with_suffix(".npy")


@torch.no_grad()
def prepare(dest,roles=(0,1)):
    torch.set_num_threads(2)
    dest.mkdir(exist_ok=True,parents=True)
    states={}
    with M.threadpool_limits(2):
        for key in D.specification():
            phase,seed,ra,burn,nz,steps=key
            f=path(dest,key)
            if phase not in roles or f.is_file():continue
            if seed not in states:
                s=rolls.Layer(ra,.005,"cpu",(64,96),torch.float64)
                init=s.random(seed,1)
                old=None
                for _ in range(burn):init,old=s.step(init,old)
                states[seed]=s,init
            s,init=states[seed]
            state,old=init,None
            frames=[s.read(state,nz)]
            for j in range(1,4*steps+1):
                state,old=s.step(state,old)
                if j%steps==0:frames.append(s.read(state,nz))
            i,j,t=locations(s).T
            data=torch.stack(frames,1)[0,t+4,i,j+nz].numpy()
            assert data.shape==(355,) and np.isfinite(data).all()
            tmp=f.with_suffix(".part")
            with tmp.open("wb")as w:np.save(w,data,allow_pickle=False)
            tmp.replace(f)
            print("exterior",key,flush=True)


def load(dest,key):
    x=np.load(path(dest,key),allow_pickle=False)
    with np.load(D.path(dest,key),allow_pickle=False)as z:
        np.testing.assert_allclose(x[:67],z["visible"],rtol=1.e-8,atol=2.e-11)
        assert np.array_equal(np.concatenate([z["prefix"],z["pos"]])[:,2][67:],np.zeros(288))
        return x,dict(z)
