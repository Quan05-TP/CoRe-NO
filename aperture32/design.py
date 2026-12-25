"""Experiment design for simultaneous mean and directional uncertainty.

All moments are study quantities. No response derivatives or other
observations from the evaluated fluid are provided to any predictor.
"""
from pathlib import Path
import numpy as np
import json
from threadpoolctl import threadpool_limits
from . import data as D

N=len(D.GRID)


def empirical(x,y):
    # A per-example weight from the source only. No test normalization
    # requires the additional design locations.
    z=x.astype(float)-x[:,D.START].mean(1,keepdims=True)
    s=np.std(z,1,keepdims=True).clip(1.e-8)
    v=np.hstack((z,y))/s
    k=(v.T@v)/len(v)
    return k,.02**2


def scenarios(root):
    for law in ("flow","Layer","Gauss","Shot"):
        for name,(x,y),g in D.source(root,law,"Study"):
            yield name,empirical(x,y)


def tangent(folder):
    for j in range(4):
        with np.load(folder/f"sensitivity{j}.npz")as f:
            for k in range(2):
                # Equal energy in each direction in the RMS basis.
                v=np.vstack((f["x"][k],f["y"][k]))
                v=v*(.12*float(f["scale"])/np.sqrt(v.shape[1]))
                yield "T"+str(j)+"HV"[k],(v@v.T,1.e-6)


def weights(names):
    w=np.array([1./(6 if k.startswith("flow")else 3 if k in
                 ("Layer","Gauss","Shot") else 8)for k in names])
    return w/w.sum()


def initial(items):
    moments=np.stack([p for p,v in items.values()])
    variance=np.array([v for p,v in items.values()])
    tr=np.trace(moments[:,N:,N:],axis1=1,axis2=2)
    assert np.isfinite(tr).all() and tr.min()>0
    return moments/tr[:,None,None],variance/tr


class Cond:
    def __init__(self,items):
        self.names=list(items)
        self.w=weights(self.names)
        self.a,self.r=initial(items)
        self.locs=[]
        self.baseline=self.energy()
        for i in D.START:self.accept(i)

    def energy(self):
        b=self.a[:,N:,N:]
        return np.square(b).sum((1,2))

    def reduction(self):
        # Standardized innovation at candidate i. g g.T is the exact
        # decrease of posterior target covariance for unit weight.
        var=self.a[:,:N,:N].diagonal(axis1=1,axis2=2)
        return self.a[:,:N,N:]/(var+self.r[:,None])[:,:,None]**.5

    def utility(self,kind):
        g=self.reduction()
        norm=(g*g).sum(2)
        if kind=="A":return self.w@norm
        if kind=="D":
            d=self.a[:,:N,:N].diagonal(axis1=1,axis2=2)
            return self.w@np.log1p(d/self.r[:,None])
        if kind in ("S","Risk"):
            b=self.a[:,N:,N:]
            f=(2.*(g*(g@b)).sum(2)-norm**2)/self.baseline[:,None]
            if kind=="S":return self.w@f
            p=(self.energy()/self.baseline)[:,None]
            # A power mean gives extra influence to poorly recovered
            # scenarios even when their total variance is small.
            return self.w@(p**3-(p-f)**3)
        raise KeyError(kind)

    def accept(self,i):
        assert i not in self.locs
        cross=self.a[:,i,:]
        r=(cross[:,i]+self.r)**.5
        h=cross/r[:,None]
        self.a-=h[:,:,None]*h[:,None,:]
        self.locs.append(int(i))

    def design(self,kind):
        while len(self.locs)<75:
            u=self.utility(kind)
            assert np.isfinite(u).all()
            u[self.locs]=-np.inf
            self.accept(np.argmax(u))
        return np.array(self.locs)


def check(items,loc):
    # Compare the sequential update with an independent batch solve.
    c=Cond(items)
    for i in loc[len(D.START):]:c.accept(i)
    a,r=initial(items)
    selection=a[:,loc]
    k=selection[:,:,loc]+r[:,None,None]*np.eye(len(loc))
    b=a-selection.transpose(0,2,1)@np.linalg.solve(k,selection)
    np.testing.assert_allclose(c.a,b,atol=1.e-8,rtol=2.e-7)
    assert np.linalg.eigvalsh(c.a[:,N:,N:]).min()>-1.e-9


def schedule(root,folder,layout,randoms=8):
    from resolve31 import sensor_pairs as P
    others=P.designs(layout)
    plan=dict(fixed=D.FIXED)
    for name in ("pilotGreedy","variance","latest"):plan[name]=others[name]
    for i,v in enumerate(P.random_designs(randoms)):plan["random"+str(i)]=v
    src=dict(scenarios(root))
    tan=dict(tangent(folder))
    flow={k:v for k,v in src.items()if k.startswith("flow")}
    sound={k:v for k,v in src.items()if not k.startswith("flow")}
    all_items=dict(**src,**tan)
    for name,data,kind in [
        ("Entropy",src,"D"),("Trace",src,"A"),("Spectral",src,"S"),
        ("Difficult",src,"Risk"),("Tangent",tan,"S"),
        ("Joint",all_items,"S"),("Worst",all_items,"Risk"),
        ("Flow",flow,"S"),("Wave",sound,"S")]:
        plan[name]=Cond(data).design(kind)
    for name,q in plan.items():
        assert len(q)==len(np.unique(q))==75
        assert np.array_equal(q[:16],D.START)
    check(all_items,plan["Joint"])
    return plan


def program(root,folder,dest,layout=Path("resolve31/development/layout_pairs.json")):
    with threadpool_limits(1):
        plan=schedule(root,folder,layout)
    table={k:D.GRID[v].tolist()for k,v in plan.items()}
    b=(json.dumps(table,sort_keys=True,separators=(",",":"))+"\n").encode()
    if dest.exists():assert dest.read_bytes()==b
    else:dest.write_bytes(b)
    for k,p in plan.items():
        if k.startswith("random"):continue
        print(k,len(set(p)&set(D.FIXED)),np.bincount(-D.GRID[p,2],minlength=5).tolist(),flush=True)
    return plan


def load(path):
    s={tuple(row):i for i,row in enumerate(D.GRID)}
    raw=json.loads(path.read_bytes())
    ans={k:np.array([s[tuple(p)]for p in v])for k,v in raw.items()}
    for v in ans.values():
        assert len(v)==len(np.unique(v))==75
        assert np.array_equal(v[:16],D.START)
    return ans
