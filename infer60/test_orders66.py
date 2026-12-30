"""Verify schedule and both new layouts on artificial pilots alone, at both distances."""
import sys
import torch
import numpy as np
from reach53.horizon_forecast import references
from reach53.aperture import design
from .ledger66 import (STRATEGY,MODEL,ORIGINAL_LINEAR as LINEAR,TRAINED,GAPS,ANALYTIC,N,LEARN,units,COUNTS,tag)
from .orders66 import constructs,analytic,choose,initial
from .layer66 import factory
from .geometry import correct
from .subspace63 import Continue


@torch.no_grad()
def test(device):
    torch.manual_seed(382244)
    torch.set_num_threads(1)
    rng=np.random.default_rng(550999)
    nets={n:factory(n).eval().to(device)for n in LEARN}
    default=torch.tensor([2,3,4],device=device)
    print(len(MODEL),len(STRATEGY),len(MODEL)*len(STRATEGY),LINEAR,flush=True)
    for g in GAPS:
        x=rng.normal(size=(20,75)).astype("f")
        x[:4]=0
        x[4:8]=45
        x[8:12]*=1.e-8
        pilot=units(x[:,:27])[0]
        packet=units(x)[0]
        banks=constructs(g,device)
        old,times=analytic(pilot,g,banks,device)
        a,b,elapsed=choose(nets,default,torch.tensor(initial(pilot,g),device=device))
        result=np.column_stack((a,old))
        assert result.shape==(len(x),len(STRATEGY)) and result.max()<6 and result.min()>=0
        assert (b[:,:N].argmax(1)==result[:,0]).all()
        law=Continue(g,device)
        p=torch.tensor(packet,device=device)
        for k in range(N):
            m=correct(p,p[:,:16],*banks[1][k])[0]
            z,r=law.adjust(p,p[:,:16],k)
            assert m.isfinite().all() and z.isfinite().all() and r.isfinite().all()
            out=references(packet,design(g)[k])
            assert tuple(out)==LINEAR and all(np.isfinite(q).all()for q in out.values())
        print("orders",g,old.shape,z.shape,m.shape,flush=True)
    print("passed_orders66",device)


if __name__=="__main__":
    test(sys.argv[1])
