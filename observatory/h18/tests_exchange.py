"""Check the representation, loss controls and measurement graph."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import torch
import numpy as np
from ..h15.source import norm
from ..h17 import cavity
from . import exchange as E,advance,sequence,losses,stock,warming,slices


class Check(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(352)
        torch.set_num_threads(1)
        self.items=sequence.pair({k:torch.randn(7,20,20)for k in sequence.REQUIRED})

    def test_transfer(self):
        for plan in ("FourHybrid","Thermal1Now"):
            d=dict(fit=[(self.items[plan],self.items["y"])],
                   aux={0:self.items["hidden"].flatten(1)})
            (x,y),=losses.dense_rows(d,1)
            z,s=norm(x)
            for kind in ("Joint","Flat","Separate","Untied","Single","Uniform","Fixed"):
                a=E.build(plan,kind,d)
                u,g=a.encode(z)
                p,b,t=a.decode(u,g,len(z)-2)
                torch.testing.assert_close(t[:,a.central],p[2:],atol=3.e-6,rtol=.0001)
                torch.testing.assert_close(a(z[:3]),p[:3],atol=3.e-6,rtol=.0001)
                err=losses.learn(a,z,y/s,len(x),len(x),"Mislinked")
                err.backward()
                assert torch.isfinite(err)
                self.assertTrue(all(torch.isfinite(v.grad).all()for v in a.parameters()if v.grad is not None))
                if kind=="Separate":
                    self.assertEqual(a.advance.theta.grad.abs().max(),0.)
                else:
                    self.assertGreater(a.advance.theta.grad.abs().max(),0.)

    def test_origin_phase(self):
        a=E.Coupled(24,"Joint")
        table,clock=a.physics()
        h=torch.randn(3,4,24)
        v,ang,f,w=a.coefficients(h,clock)
        torch.testing.assert_close(w.sum(2),torch.ones_like(w[:,:,0]))
        def evolve(x,t):return advance.shift(x,ang[:,:,None],t*f)
        torch.testing.assert_close(evolve(evolve(v,-3.),5.),evolve(v,2.))
        y,t=a(h,len(h))
        torch.testing.assert_close((evolve(v,2.)).flatten(2)@table,y)
        for j,time in enumerate(a.time):
            torch.testing.assert_close((evolve(v,time)).flatten(2)@table,
                                       t.view(3,4,5,100)[:,:,j])

    def test_schedule(self):
        for slot in range(4):
            cfg=[warming.schema(slot,j)for j in range(slices.NSTEPS)]
            self.assertEqual([cfg.count(k)for k in ("forced","slow","broad")],[8,8,16])
        with TemporaryDirectory()as tmp:
            p=Path(tmp)
            (p/"slices").mkdir()
            for slot in range(8):
                n,steps,_,half,_,gap=warming.settings(slot,0)
                cavity.save(self.items,p/"slices"/f"s{slot:02d}.0000.npz",n=n,
                    seed=slices.BASE+slot,params=np.zeros((14,3)),wall=0.,
                    cadence=gap/steps,half=half,schema=warming.schema(slot,0))
            with patch.dict(stock.META,{"slices":(1,14,slices.BASE)}):
                rec=stock.extra(p,"slices")
                self.assertEqual(rec["n"],112)
                self.assertEqual(rec["counts"]["dev"],112)
                self.assertEqual(rec,stock.extra(p,"slices"))
