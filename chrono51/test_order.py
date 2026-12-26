"""Reconstruction, receipt and grouping checks on synthetic inputs only."""
from pathlib import Path
import unittest
from threadpoolctl import threadpool_limits
import torch
import numpy as np
from . import order as L,signals as S,forward as F,audit as A,paired as P,statistics as Z
from interior50 import extra as E
import itertools


class OrderingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(509)
        cls.v=S.source("Cross","cpu",1,8)

    def test_signed(self):
        v=self.v[:64]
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
                torch.testing.assert_close(-y,net(-x),rtol=1.e-4,atol=1.e-4)
                torch.testing.assert_close(y,net(x.flip(0)).flip(0),rtol=1.e-4,atol=1.e-4)
                torch.testing.assert_close(net(2*x),2*y,rtol=1.e-4,atol=1.e-4)
                net.mode="Potential"
                a=net(x)
                net.mode="Memory"
                torch.testing.assert_close(y,a+net(x),rtol=1.e-4,atol=1.e-4)
                net.mode="OpenPath"
                if k=="NoGate":torch.testing.assert_close(net(x),y)
                if k=="NoPath":torch.testing.assert_close(y,a)
                if k=="NoPotential":torch.testing.assert_close(a,torch.zeros_like(a))
                torch.testing.assert_close(a[:,2],torch.zeros_like(a[:,2]))

    def test_all_permutations(self):
        net=L.factory("Cross",L.PRIMARY)
        net.eval()
        x=self.v[:88,:75]
        f,s,q,level,_=net.symmetry(x)
        self.assertTrue((level>=0).all()and(level<=1.000001).all())
        posterior=[]
        for perm in itertools.permutations(range(3)):
            y=x.reshape(-1,3,25)[:,list(perm)].reshape(-1,75)
            g,t,r,w,_=net.symmetry(y)
            posterior.append(r.softmax(1)[:,1])
            close=lambda a,b:torch.testing.assert_close(a,b,rtol=1.e-4,atol=1.e-4)
            close(g,f[:,list(perm)])
            close(t,s)
            close(q[:,list(perm)],r)
            close(level,w)
            net.mode="Potential"
            if perm==(0,2,1):close(net(x)[:,0],-net(y)[:,0])
        close(torch.stack(posterior).mean(0)*3.,torch.ones(len(x)))
        zero=torch.zeros_like(x)
        close(net(zero),torch.zeros(len(x),3,16))
        close(net.symmetry(zero)[3],torch.zeros(len(x),1))

    def test_inference(self):
        x=self.v[:42,:75]
        net=L.factory("Cross",L.PRIMARY)
        net.eval()
        with torch.no_grad():
            z=F.learned(net,[x,x,x])
            F.check(L.PRIMARY,z,len(x))
            q=z["confidence"][:,:,4:]
            self.assertTrue(((q>=0)&(q<=1.00001)).all())
            a,b=Z.analyze(self.v[:42,75:91].numpy(),z["pred"][0,:,0],z["confidence"][:,0])
            self.assertEqual(len(a),len(Z.METERS))
            self.assertTrue(np.isfinite(a).all()and np.isfinite(b).all())
            u=F.factory("Cross","OrbitFlow")
            r=F.factory("Cross","Unblocked")
            r.load_state_dict(u.state_dict())
            u.mode="Unblocked"
            torch.testing.assert_close(r(x),u(x))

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
        self.assertEqual(len(list(A.inventory(Path("."),"Pressure"))),437)
        self.assertEqual((len(F.LEARNED),len(F.PLAIN),len(F.ALL)),(27,33,45))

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
