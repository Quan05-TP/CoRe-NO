import unittest
import torch
import numpy as np
from .stencil import tables,model,MODES
from .cut_fit import Masked,measure,outage,objective,ARMS,search_schedule,TUNING
from .frames import Public
from .source import CATALOG,INDEX
from .geometry import PRIMARY


def samples(n=36):
    torch.manual_seed(62381)
    z=torch.randn(n,125)
    z[:,75]=torch.tensor([INDEX[PRIMARY[k%12],0]for k in range(n)])
    z[:,76]=.173
    return z


class Tests(unittest.TestCase):
    def test_screen(self):
        jobs=sum(search_schedule(ARMS),[])
        self.assertEqual(len(jobs),len(ARMS)*6)
        self.assertEqual(len({tuple(x)for x in jobs}),len(jobs))

    def test_stations(self):
        x=samples(len(CATALOG))
        x[:,75]=torch.arange(len(CATALOG))
        a=outage(x,510,True)
        b=outage(x,510,True,11)
        self.assertTrue(torch.equal(a,b))
        for i,(l,_)in enumerate(CATALOG):
            m=a[i,125:].view(l.frames,-1)
            self.assertTrue((m==m[0]).all())
            self.assertEqual(int((m==0.).sum()),l.frames*5)
            self.assertEqual(float(a[i,:75][~m.flatten().bool()].abs().max()),0.)
        self.assertTrue(torch.equal(a[:,75:125],x[:,75:125]))

    def test_solve(self):
        t=tables()
        c=t["krig"].view(-1,64,4,6,6)
        q=t["quadratic"].view_as(c)
        self.assertEqual(float(c[:,0].abs().max()),0.)
        self.assertLess(float((c[:,1:].sum(-2)-1.).abs().max()),2.e-6)
        self.assertLess(float(q.sum(-2).abs().max()),9.e-6)
        for k in range(1,64):
            missing=[j for j in range(6)if not ((k>>j)&1)]
            self.assertTrue((c[:,k,:,missing]==0).all())
            self.assertTrue((q[:,k,:,:,missing]==0).all())

    @torch.no_grad()
    def test_preserve(self):
        p=Public()
        x=samples()[:,:77]
        v=outage(x,537,True)[:,77:].bool()
        a,m,c,t,s=p(x,v)
        keep=m[:,-1:].bool().expand_as(a)
        for k in MODES:
            r=model(k).eval()
            z,m1,c1,t1,s1=r.public(x,v)
            self.assertTrue(torch.equal(a[keep],z[keep]))
            for u,w in zip((m,c,t,s),(m1,c1,t1,s1)):self.assertTrue(torch.equal(u,w))
            y=x.clone()
            y[:,:75][~v]=float("nan")
            self.assertTrue(torch.equal(r(x,v),r(y,v)))
            y[:,:75]=7.-3.*x[:,:75]
            torch.testing.assert_close(r(y,v),-3.*r(x,v),atol=1.e-5,rtol=4.e-5)
            self.assertTrue(torch.equal(r.public(x)[0],p(x)[0]))

    def test_cost(self):
        x=samples(9)
        u=outage(x,1)
        for k in ("Stencil","InverseDistance","Senseiver","FreeGain"):
            net=Masked(k)
            loss=objective(net,u,.36)
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            self.assertTrue(all(torch.isfinite(p.grad).all()for p in net.parameters()if p.grad is not None))
            self.assertIsNone(net.valid)
            with torch.no_grad():
                a=measure(net,u,3)
                b=measure(net,u,8)
                np.testing.assert_allclose(a,b,atol=1.e-5,rtol=1.e-5)


if __name__=="__main__":unittest.main()
