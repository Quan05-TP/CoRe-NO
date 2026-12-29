import unittest

import torch
from .frontier import Ray,ARMS,objective,slopes,solve,DELTA,BINS,CAP,centered
from .aperture_source import WIDTH,choose
from .frontier_fit import balanced
from .horizon_readers import ALL


class Frontier(unittest.TestCase):
    def test_projection(self):
        torch.manual_seed(844)
        y=torch.randn(31,16,dtype=torch.double)
        p=torch.randn_like(y)
        t=torch.cat((torch.zeros(1),DELTA*(torch.arange(BINS)+.5))).double()
        s=slopes(y,p,t)
        self.assertTrue(((s[:,1:]-s[:,:-1])>=-1.e-11).all())
        self.assertTrue((slopes(y*0,p,t)==1).all())
        self.assertTrue((slopes(-p,p,t)>0.99).all())
        exact=(centered(y)*centered(p)).sum(1)/centered(p).square().sum(1)
        fit=solve(s,"Resolvent")[:,0]
        self.assertTrue(((fit-exact.clamp(0.,CAP)).abs()<DELTA).all())
        torch.testing.assert_close(slopes(y*1.e-16,p*1.e-16,t),s)

    def test_no_label_or_unpaid_input(self):
        torch.manual_seed(378)
        x=torch.randn(18,WIDTH)
        x[:,27]=torch.arange(18)//6
        x[:,28]=.035
        a=torch.arange(18)%6
        q=choose(x,a)
        h=x.clone()
        hidden=h[:,29:-16].view(18,6,48)
        hidden[torch.arange(6)[None]!=a[:,None]]=torch.nan
        h[:,-16:]=torch.nan
        torch.testing.assert_close(choose(h,a),q)
        for arm in ARMS:
            m=Ray(arm)
            u=objective(m,torch.cat((x,a[:,None]),1))
            u.backward()
            self.assertTrue(torch.isfinite(u))
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters()))
            with torch.no_grad():
                dc,b,z,unit=m.path(q)
                self.assertEqual(z.shape,(len(q),BINS+1))
                if arm!="FlatRisk":self.assertTrue((z[:,1:]>=z[:,:-1]).all())
                f=q.clone()
                f[:,:75]=1.3-1.9*f[:,:75]
                torch.testing.assert_close(m(f),-1.9*m(q),atol=5.e-6,rtol=5.e-4)
                f[:,:75]=3.
                self.assertEqual(float(m(f).abs().max()),0.)

    def test_schedule(self):
        for group in (ALL,ARMS):
            orders=[balanced(group,k)for k in range(8)]
            for name in group:self.assertEqual(len({q.index(name)for q in orders}),8)
