"""Reconstruction, receipt and grouping checks on synthetic inputs only."""
from pathlib import Path
import unittest
from threadpoolctl import threadpool_limits
import torch
import numpy as np
from . import lift as L,signals as S,forward as F,audit as A,paired as P,statistics as Z,extra as E


class LiftTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(509)
        cls.v=S.source("Cross","cpu",1,8)

    def test_signed(self):
        v=self.v[:72]
        x=v[:,:75]
        for k in L.NAMES:
            net=L.factory("Cross",k)
            loss=net.loss(v,None)
            loss.backward()
            self.assertTrue(torch.isfinite(loss))
            self.assertTrue(all(t.grad is not None and torch.isfinite(t.grad).all()for t in net.parameters()))
            with torch.no_grad():
                y=net(x)
                self.assertEqual(y.shape,(len(x),3,16))
                if k!="DeepWide":torch.testing.assert_close(-y,net(-x),rtol=1.e-4,atol=1.e-4)
                torch.testing.assert_close(y,net(x.flip(0)).flip(0),rtol=1.e-4,atol=1.e-4)
                torch.testing.assert_close(net(2*x),2*y,rtol=1.e-4,atol=1.e-4)
                if k in L.NAMES[:-3]:
                    net.mode="Incoming"
                    a=net(x)
                    net.mode="Remote"
                    torch.testing.assert_close(y,a+net(x),rtol=1.e-4,atol=1.e-4)
                    if k=="LocalOnly":torch.testing.assert_close(y,a)
                    if k=="NoLinear":torch.testing.assert_close(a,torch.zeros_like(a))
                    net.mode="Uniform"
                    if k=="NoReadout":torch.testing.assert_close(net(x),y)

    def test_confidence_gradient(self):
        net=L.Lift("Cross",L.PRIMARY)
        v=self.v[:46]
        loss=net.loss(v,None)
        loss.backward()
        gradients={k:t.grad.clone()for k,t in net.named_parameters()if not k.startswith("price.")}
        net.zero_grad(set_to_none=True)
        y,s=net.estimate(v[:,:75])
        e=y-v[:,75:].reshape_as(y)/s
        (e.square().mean(-1)+1.e-5).sqrt().mean().backward()
        for k,t in net.named_parameters():
            if k in gradients:torch.testing.assert_close(t.grad,gradients[k])
            else:self.assertIsNone(t.grad)

    def test_units_and_crops(self):
        p=np.array([[j,a,s,t] for j in range(2)for a in E.LARGE for t in range(6)
                    for s in E.WIDTHS for _ in range(16)],dtype="i")
        w=np.array([[j,a,s,t]for j in range(2)for a in range(3504,3632)for t in (8,14)
                    for s in (1,3)for _ in range(4)],dtype="i")
        for name,m in (("Pressure",w),("Porous",p)):
            _,q,i=Z.force(name,m)
            n=Z.MULT[name][0]
            self.assertTrue(np.all(q[:2*n].sum(0)==1))
            self.assertEqual([v[1:]for v in i["groups"][:n]],[v[1:]for v in i["groups"][n:]])
        self.assertEqual(np.stack(list(E.crops(np.ones((384,384))))).shape,(64,len(E.SITES)))
        self.assertEqual(len(list(A.inventory(Path("."),"Pressure"))),389)
        self.assertEqual((len(F.LEARNED),len(F.PLAIN),len(F.ALL)),(24,31,42))

    def test_manual_aggregate(self):
        data={}
        for key,n in (("Pressure",128),("Porous",6)):
            v=np.ones((2,8,1,3,len(F.ALL),2*n))
            v[...,P.S.I,:n]=.7
            v[...,P.S.I,n:]=.8
            v[...,P.S.IDS.index(("Cross","Plain")),:n]=.9
            data[key]=dict(cost=v)
        with threadpool_limits(1):rows=P.combined(data)
        for r in rows:
            if r["pool"]=="same":
                expected=100.*(1.-.75/.95)
                self.assertAlmostEqual(r["gain"],expected)
                self.assertAlmostEqual(r["lo"],expected)
                self.assertEqual(r["wins"],8)


if __name__=="__main__":unittest.main()
