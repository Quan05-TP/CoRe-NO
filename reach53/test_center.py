import tempfile,unittest
from pathlib import Path
import numpy as np
import torch
from .center import pool,focused
from .center_plan import PANELS,UNITS,ARMS,METHODS,NOMINEE
from .center_score import assess,analysis,TICKS
from .pilot import build
from .budget import common_loss
from .test_witness import sample
from .frames import risk,split
from . import center_plan
from .witness_blind import roster,root


class Tests(unittest.TestCase):
    def test_pool(self):
        torch.manual_seed(87412)
        f=torch.randn(12,8,3,16,dtype=torch.float64)
        w=torch.randn_like(f)
        z=torch.randn_like(f[:,:,:,:1])
        def c(a):return a-a.mean(-1,True)
        torch.testing.assert_close(c(pool(f,w)),c(pool(f+z,w)),rtol=1.e-12,atol=1.e-13)
        self.assertGreater(float((c(pool(f,w,False))-c(pool(f+z,w,False))).abs().max()),.1)
        q=torch.randn_like(f[:,:,:,:1]).expand_as(f)
        torch.testing.assert_close((f*q.softmax(1)).sum(1),pool(f,q))
        self.assertLess(float(c(pool(torch.zeros_like(f)+z,w)).abs().max()),1.e-13)
        torch.testing.assert_close(pool(-f,w),-pool(f,w))

    def test_no_cross_example_input(self):
        a=sample()
        b=a.clone()
        b[:,:75]=3.-b[:,:75]
        b[:,77:]*=37.
        for name in ARMS:
            torch.manual_seed(912)
            m=build(name)
            with torch.no_grad():
                u=m(a[:,:77]);v=m(b[:,:77])
                torch.testing.assert_close(u,-v,atol=2.e-6,rtol=5.e-5)
                torch.testing.assert_close(u[0],m(a[:1,:77])[0],atol=2.e-6,rtol=5.e-5)
            e=common_loss(m,a)
            self.assertTrue(torch.isfinite(e))
            e.backward()
            grads=[p.grad for p in m.parameters()if p.grad is not None]
            self.assertTrue(len(grads)>20 and all(torch.isfinite(g).all()for g in grads))

    def test_frozen_compatibility(self):
        a=sample()
        for key in ("NoProduct","Flow","RelayPlain"):
            other={"NoProduct":"NoProductFocus","RelayPlain":"RelayFocus","Flow":"FlowFocus"}[key]
            torch.manual_seed(89)
            old=build(key)
            torch.manual_seed(89)
            new=build(other)
            self.assertEqual(list(old.state_dict()),list(new.state_dict()))
            torch.testing.assert_close(old(a[:,:77]),new(a[:,:77]),atol=0.,rtol=0.)
            self.assertFalse(torch.allclose(common_loss(old,a),common_loss(new,a)))
        torch.manual_seed(97)
        m=build("Partition")
        torch.manual_seed(97)
        n=build(NOMINEE)
        torch.testing.assert_close(m(a[:,:77]),n(a[:,:77]),atol=0.,rtol=0.)
        self.assertEqual([p.shape for p in m.parameters()],[p.shape for p in build("NoProduct").parameters()])

    def test_objective(self):
        y=sample()[:,77:].reshape(-1,3,16)
        p=.4*y.roll(1,0)
        v=.2*risk(y,p)+.8*risk(split(y)[1],split(p)[1])
        expected=(v@torch.tensor([.8,.1,.1])).mean()
        torch.testing.assert_close(focused(y,p,NOMINEE,.36),expected)
        self.assertEqual(float(focused(y,p,"EqualFocus",.36)),float(v.mean()))

    def test_archives(self):
        ext=("new",center_plan)
        nets,p=roster(ext)
        self.assertEqual(len(nets),64)
        self.assertEqual(PANELS,p)
        for m,h in [("Witness","witness"),("NoProduct","base"),("Resolve","more"),
                    ("PartitionFocus","new"),("CenterOnly","new")]:
            self.assertEqual(root("witness","base","more",m,ext),h)
        self.assertEqual(len(roster(None)[0]),56)

    def test_decision(self):
        with tempfile.TemporaryDirectory()as name:
            for t in TICKS:
                for p,n in zip(PANELS,UNITS):
                    x=np.ones((8,len(METHODS),n,3,5))
                    x[:,METHODS.index(NOMINEE),:,:,:2]=(.8,.96)
                    np.savez(Path(name)/(p+t+".npz"),cost=x)
            s,c=analysis(Path(name),reps=31)
            self.assertTrue(assess(c,True)["joint"])
            self.assertFalse(assess(c,False)["passed"])
            self.assertEqual(len(s),len(METHODS)*2*(4*3+2))
            for z in c:
                if z["reference"]=="CenterOnly":z["lo_pc"]=-.2
            self.assertFalse(assess(c,True)["joint"])
            self.assertTrue(assess(c,True)["passed"])
            for z in c:
                if z["reference"]=="FullSet" and z["panel"]=="Macro":z["passed"]=False
            self.assertFalse(assess(c,True)["passed"])
