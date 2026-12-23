import unittest
import torch
from ..h15.source import rms,norm
from ..h15 import fit
from ..h18 import sequence
from . import physical,pilot

class Check(unittest.TestCase):
    def test_scores(self):
        torch.set_num_threads(1)
        torch.manual_seed(11234)
        a=sequence.pair({k:torch.randn(8,20,20)for k in sequence.REQUIRED})
        x=a["FourHybrid"]
        y=a["y"]
        d=dict(fit=[(x,y)],aux={0:a["hidden"].flatten(1)})
        p=.5*y+torch.randn_like(y)*.2
        s=norm(x)[1]
        for kind in ("Real","Relative","Bound","One","Mid"):
            for full in (False,True):
                rows=physical.rows(d,1,kind,full)
                (z,v,_),_=fit.bundle(rows,73,"test")
                w=v[:,516:517] if full else v[:,16:17]
                torch.testing.assert_close((rms(v[:,:16])*w).mean(),torch.tensor(1.))
                if kind=="Real":
                    torch.testing.assert_close((rms((p-y)/s)*w).mean(),rms(p-y).mean()/rms(y).mean())
                m=pilot.make("FourHybrid","Rim.Joint" if full else "Dispatch.NoLaw",d)
                cost=physical.learn(m,z,v,16 if full else 0,16 if full else 0,kind)
                cost.backward()
                assert all(t.grad is None or torch.isfinite(t.grad).all() for t in m.parameters())
                self.assertTrue(bool(torch.isfinite(cost)))
