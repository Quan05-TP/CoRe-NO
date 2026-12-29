import unittest
import numpy as np
import torch
from .aperture_source import generate,choose
from .aperture_fit import fixed_actions
from .aperture import contract,available,N,CORE
from .horizon_readers import MORE,build,objective
from .horizon_data import inventory,work,extract,PANELS,COUNTS,WINDOWS


class TestExtra(unittest.TestCase):
    def test_schedule(self):
        seen=set()
        sizes={p:0 for p in PANELS}
        for f in inventory():
            assert f.end<=f.size
            for i,j,c in work(f):
                assert (f.panel,i)not in seen and j<f.rows
                seen.add((f.panel,i))
                pitch=(1,3,6)if f.panel in PANELS[:2]else (1,3)
                sizes[f.panel]+=sum(3*(1+(18*p<=f.h//4))*(1+(18*p<=f.w//4))for p in pitch)
        self.assertEqual(len(seen),sum(COUNTS[:-1]))
        self.assertEqual(tuple(sizes[k]for k in PANELS[:-1]),WINDOWS[:-1])

    def test_interior(self):
        rng=np.random.default_rng(73471)
        field=rng.normal(size=(5,128,128))
        p=extract(field,np.arange(5),[(64,64)],3,3)
        for i,j in CORE:field[-1,64+i*3,64+j*3]+=10
        q=extract(field,np.arange(5),[(64,64)],3,3)
        np.testing.assert_array_equal(p["pool"],q["pool"])
        np.testing.assert_allclose(q["y"]-p["y"],10.,atol=1.e-5)

    def test_control(self):
        raw=generate(0,0,1,n=3,repeats=4,device="cpu")
        v=fixed_actions(raw,142)
        x=choose(raw,v[:,-1].long())
        for name in MORE:
            r=build(name)
            h=r(x)
            assert h.shape==(len(v),16)and torch.isfinite(h).all()
            u=objective(r,v)
            u.backward()
            assert all(t.grad is not None and torch.isfinite(t.grad).all()for t in r.parameters()),name
            if name in ("OpenMix","Contrast","SignedMLP","SignedBranch"):
                s=x.clone()
                s[:,:75].neg_()
                torch.testing.assert_close(r(s),-h)
