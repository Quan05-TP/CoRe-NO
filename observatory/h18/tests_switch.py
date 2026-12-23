"""Validate that interventions neither update weights nor mix layouts."""
import unittest
import torch
import numpy as np
from . import assess,predict,sequence,matrix as B
from ..h15.source import norm

class TestSwitch(unittest.TestCase):
    @torch.no_grad()
    def test_diagnostic(self):
        torch.manual_seed(41005)
        torch.set_num_threads(1)
        d=sequence.pair({k:torch.randn(9,20,20)for k in sequence.REQUIRED})
        for arm in ("Rim.Joint","Dual.Rim","Transfer.Joint","Dual.Transfer"):
            views={}
            for name in B.PLANS:
                x=d[name]
                m=B.network(name,arm,dict(fit=[(x,d["y"])]))
                m.eval()
                z,s=norm(x)
                field=predict.decoded(m,z,s)
                info=predict.switches(m,arm,z,s)
                torch.testing.assert_close(field,predict.decoded(m,z,s))
                self.assertEqual(m.advance.kind,"Joint")
                if "fit" in info:
                    self.assertEqual(set(info),{"fit","Off"})
                    a,b,r=info["fit"].T
                    self.assertTrue((b<=a+1.e-5).all())
                    self.assertGreater(float((a-b).max()),0.)
                else:self.assertEqual(set(info),{"Uniform","Separate","Single"})
                for k,t in info.items():
                    if k!="fit":
                        self.assertEqual(t.shape,field.shape)
                        self.assertGreater(float((t-field).abs().max()),0.)
                views[name]={k:t.numpy()[None].astype(float) for k,t in info.items()}
                views[name]["hidden"]=field.numpy()[None].astype(float)
            p=assess.O.choose(views,np.arange(len(x))[None]%2)
            ix=np.arange(6)
            stats=assess.changes(p,ix,p["hidden"][:,ix].reshape(1,-1,5,10,10),
                                 d["hidden"].numpy().reshape(-1,5,10,10)[ix])
            if "fit" in p:self.assertEqual(stats["Off"]["deep"]["violations"],0)
            else:self.assertEqual(len(stats["Single"]["phase"]),5)
