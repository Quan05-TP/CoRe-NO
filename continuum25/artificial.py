"""Deterministic full-scale exercise of reductions on artificial fields.

No test data, histories, checkpoints or authentic response files are read.
Trial identity is used for shapes only. There is no path from this test
fixture into the real manifest or commitment.
"""
from pathlib import Path
import sys
import numpy as np
from . import geometry as g,reduce_host as D
I,R,E=g.I,g.R,g.E


def per(j):
    return np.random.default_rng(710483+j)


def cases():
    u=[np.arange(n)for n in R.COUNTS]
    u[3]*=0
    u[4]//=3
    u[5]//=2
    s=np.arange(92)
    return np.hstack(u),(np.column_stack((s//5+10,s%4/100.)),s%3)


class Artificial:
    def __init__(self):
        r=per(0)
        x=(r.normal(size=(2,g.TOTAL,75))*.04).astype("f4")
        x[1,:,:16]=x[0,:,:16]
        x[:,g.LOOK+2*g.M*4:]+=.5
        x[:,g.LOOK+2*g.M*4+4,:16]-=.5
        x[:,R.CUT["Porous"].start:R.CUT["Collision"].stop]+=.5
        self.x=x
        self.strip=r.standard_normal((g.LOOK,160))*.025
        self.y=np.vstack((R.core(self.strip),r.standard_normal((g.SIM,16))*.01))
        self.mask=g.invert_policy(self.x)
        self.consumed=set()
        self.doc=dict(replay={k:k for k in I.MODES},
                      analytical={m+"_"+a+".npz":dict(seconds=2.,setup=.5,training=12.)
                                  for a in R.NUMERIC for m in R.LAYOUTS})

    def reference(self,mode,arm):
        j=R.REF.index(arm)
        if j==0:
            return np.zeros((g.TOTAL,16)),0.
        r=per(52+j+10*R.LAYOUTS.index(mode))
        return .30*self.y+.006*r.standard_normal(self.y.shape),2.

    def npz(self,name):
        import io
        m=name.split("_")[1]
        f=io.BytesIO()
        np.savez(f,input=m,output=per(778+len(name)).normal(size=(g.LOOK,16))*.01)
        f.seek(0)
        return np.load(f,allow_pickle=False)

    def read(self,mode,arm,seed,budget):
        i=R.SEEDS.index(seed)
        j=R.NAMES.index(arm)
        l=R.LAYOUTS.index(mode)
        q=R.BUDGETS.index(budget)
        r=per(1000+2*(j+g.A*(i+g.NS*q))+l)
        # Disadvantages outside the first two external panels. Ensure a
        # close rival in each one and heterogeneous signed noise.
        w=np.full((g.TOTAL,1),.44+.005*j)
        if not j:
            w[:960]=.80
            w[960:g.LOOK]=.19
        a=.006+r.random()*.002
        scale=r.uniform(.65,1.1,size=g.TOTAL)
        scale[12]=0.
        p=w*self.y+r.standard_normal(self.y.shape)*a
        d=dict(deep=p,factor=scale)
        if arm in g.PROFILES:
            u=w[:g.LOOK]*self.strip+r.normal(size=self.strip.shape)*a
            u[:,I.CORE]=p[:g.LOOK]
            d["strip"]=u
        if not j:
            f=r.random((g.TOTAL,13))
            f[:,0]=scale
            f[:,1]*=1.9
            f[:,2]=np.maximum(1.,f[:,1])**(-2)
            d.update(features=f,logits=r.standard_normal((g.TOTAL,9)),
                     action=p*.5,frozen=r.normal(size=(g.J,4,3,16))*.002)
        return d


def history():
    u=Artificial().y[:g.LOOK]
    rng=per(20)
    out=np.empty((3,g.NS,g.LOOK,43))
    for i in range(g.NS):
        for j in range(43):
            out[:,i,:,j]=g.rms(.65*u+rng.standard_normal((3,g.LOOK,16))*.006)
    return out


def run(dest,part):
    if (dest/"scoring").exists()or (dest/"index.json").exists():
        raise ValueError("use a separate testing directory")
    path=dest/part
    path.mkdir(parents=True,exist_ok=True)
    s=Artificial()
    files=D.controls(s,path)if part=="aux"else D.budget(s,part,path)
    print("artificial",part,len(files),sum((path/k).stat().st_size for k in files))


if __name__=="__main__":
    for part in sys.argv[2:]:
        run(Path(sys.argv[1]),part)
