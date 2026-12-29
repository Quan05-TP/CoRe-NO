import unittest
import torch
from .phase_reader import ARMS,build,weights
from .budget import common_loss
from .test_witness import sample
from .test_quadrature import problem
from .geometry import PRIMARY
from .source import INDEX


class TestReader(unittest.TestCase):
    def test_gate(self):
        q=torch.randn((53,3,2,2))
        for k in ARMS:
            a=weights(q,k)
            self.assertEqual(a.shape,(53,2,3,2))
            self.assertTrue((a>=0).all() and (a.sum(1)<=1.).all())
            if k=="FoldedOnly":self.assertTrue((a[:,1]==0.).all())
            if k=="EqualAlias":torch.testing.assert_close(a[:,1],a[:,0])
            if k in ("OnlyResidual","BlindWave","Unmoved"):self.assertEqual(float(a.sum()),0.)

    def test_masks(self):
        torch.manual_seed(578966)
        a=sample()
        for name in ARMS:
            net=build(name)
            value=common_loss(net,a)
            value.backward()
            self.assertTrue(all(w.grad is not None and torch.isfinite(w.grad).all()for w in net.parameters()))
            with torch.no_grad():
                x=a[:,:77].clone()
                keep=torch.rand_like(x[:,:75])>.15
                y=net(x,keep)
                x[:,:75]=torch.where(keep,-x[:,:75],1000.)
                torch.testing.assert_close(net(x,keep),-y,atol=3.e-6,rtol=2.e-5)
                x[:,:75]=0.
                self.assertEqual(float(net(x).abs().max()),0.)

    def test_time_units(self):
        # Saturate the analytic mixture and compare to an exactly compatible single wave.
        net=build("Phasor").double().eval()
        for l in PRIMARY:
            for h,f1,f2 in ((0,.38,1.31),(1,1.81,2.72)):
                if l.step==1 and h:continue
                x,mask,xy,step,c,y,w,k=problem(l,slow=f1,fast=f2)
                p=torch.cat((x.reshape(len(x),-1),torch.full_like(step[:,None],INDEX[l,0]),step[:,None]),1)
                with torch.no_grad():
                    net.alias.weight.zero_()
                    net.alias.bias[::2].fill_(60.)
                    net.alias.bias[1::2].fill_(60.*(-1)**h)
                    v=net(p)
                    # The output clipping protects training for very small measured differences.
                    scale=net.public(p)[-1]
                    torch.testing.assert_close(v,(y/scale).clamp(-6.,6.)*scale,atol=1.e-8,rtol=1.e-7)
