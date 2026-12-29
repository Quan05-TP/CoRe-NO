import unittest
import torch
import numpy as np
from .wavelength import ARMS,build,features
from .budget import common_loss
from .frames import Public
from .compass_dev import scores
from .test_witness import sample


class TestScale(unittest.TestCase):
    def test_local(self):
        p=Public()
        a=sample()
        z,m,c,t,s=p(a[:,:77])
        v,g,e,line=p.orient(z,m,c,t)
        edges,meta,k=features(v,g)
        self.assertEqual(edges.shape,e.shape)
        self.assertEqual(meta.shape,(len(a),8,8))
        self.assertGreater(float(k.min()),0.)
        edge,shape,f=features(-v,g)
        torch.testing.assert_close(edge,-edges)
        torch.testing.assert_close(k,f)
        torch.testing.assert_close(meta,shape)
        for name in ARMS:
            net=build(name)
            loss=common_loss(net,a)
            loss.backward()
            self.assertTrue(all(w.grad is not None and torch.isfinite(w.grad).all() for w in net.parameters()))
            with torch.no_grad():
                x=a[:,:77].clone()
                keep=torch.rand_like(x[:,:75])>.15
                y=net(x,keep)
                x[:,:75]=torch.where(keep,2.-.7*x[:,:75],-575.)
                torch.testing.assert_close(net(x,keep),-.7*y,atol=2.e-6,rtol=2.e-5)
                x[:,:75]=0.
                self.assertEqual(float(net(x).abs().max()),0.)

    def test_summaries(self):
        y=np.random.default_rng(54).normal(size=(40,16))
        p=np.broadcast_to(y*.4,(12,len(y),16)).copy()
        p[:4]=y
        tab=scores(y,p)
        for k in ("spatial","full","first","rest"):
            self.assertAlmostEqual(tab["4"][k],0.)
            self.assertAlmostEqual(tab["14"][k],.6)
            self.assertAlmostEqual(tab["0"][k],.4)
        self.assertAlmostEqual(tab["0"]["amplitude"],np.sqrt((1+.16+.16)/3))
