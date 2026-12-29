import unittest
import torch
from .test_quadrature import problem
from .odd_probe import SCHEDULES, observe74, issue, paid_value, resolve, retrieve


class TestOdd(unittest.TestCase):
    def test_recovery(self):
        for l in SCHEDULES:
            for lo,hi,a in ((.4,1.28,0),(1.85,2.78,1)):
                even,_,p,s,c,y,w,k=problem(l,slow=lo,fast=hi)
                phi=torch.linspace(.24,5.,len(w),dtype=w.dtype)
                mid=torch.cos(k@p[0].T+phi[:,None]+w[:,None])+3.25
                x=observe74(even)
                self.assertEqual(x.shape,(len(w),74))
                r=issue(x,l)
                torch.testing.assert_close(r["branch"][:,a],mid)
                j=r["site"]
                dis=(r["branch"][:,0]-r["branch"][:,1]).abs()
                torch.testing.assert_close(paid_value(dis,j),dis.amax(1))
                scalar=paid_value(mid,j)
                ans,act=resolve(r,j,scalar)
                self.assertTrue((act==a).all())
                torch.testing.assert_close(ans,y[:,0])
                # Any bounded perturbation below the half-gap gives the same decision.
                shift=paid_value(dis,j)*.499
                for sign in [-1.,1.]:
                    pred,_=resolve(r,j,scalar+sign*shift)
                    torch.testing.assert_close(pred,ans)

    def test_private(self):
        x=torch.randn((96,5,25),dtype=torch.double)
        l=SCHEDULES[-1]
        y,_,r=retrieve(x,l)
        private=x.clone()
        private[:,0,24]=1.e6
        private[:,1]=2.e6
        private[:,3]=3.e6
        site=r["site"]
        private[:,3].scatter_(1,site[:,None],paid_value(x[:,3],site)[:,None])
        y2,_,r2=retrieve(private,l)
        torch.testing.assert_close(r["site"],r2["site"])
        torch.testing.assert_close(y["OddMax"],y2["OddMax"])

    def test_degenerate(self):
        for l in SCHEDULES:
            y,_,r=retrieve(torch.full((26,5,25),1.3,dtype=torch.double),l)
            for v in y.values():self.assertLess(abs(v).max(),1.e-12)
