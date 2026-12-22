"""Run without public responses or target inputs."""
import unittest
import torch,numpy as np
from pathlib import Path
from . import protocol as P,seal,formal,source,movie,pack,reader,predict
from . import acquire,pilots,retarded,innovation,laws,modalcheck,mechanism,recovery
from . import uniqueness,stack,multi

torch.set_num_threads(1)

class Geometry(unittest.TestCase):
    def test_layouts(self):
        prior=None
        for name in P.ACQUISITION:
            plan=pack.layout(name)
            self.assertEqual(plan.shape,(75,4))
            self.assertEqual(len(set(multi.index(plan))),75)
            self.assertFalse(((plan[:,:2]>=5)&(plan[:,:2]<15)).all(1).any())
            self.assertTrue((plan[:,2]<=0).all())
            if prior is not None:np.testing.assert_array_equal(prior,plan[:16])
            prior=plan[:16].copy()
            if name in P.PLANS:
                self.assertEqual(plan[:,3].sum(),0)
                self.assertGreaterEqual(plan[:,2].min(),-32)
        self.assertEqual(len(set(P.NEURAL)),26)
        self.assertEqual(len(set(P.CLOSED)),12)
        self.assertEqual(len(set(P.REPLAY)),12)
        self.assertTrue(set(P.STRICT)<=set(P.NEURAL))
        self.assertTrue(set(P.REPLAY)<=set(P.NEURAL))
        self.assertEqual(len(set(P.SEEDS)),8)

    def test_matrix(self):
        self.assertEqual(len(seal.inventory()),1062)
        for slot in range(8):
            both=formal.sources(None,P.PLANS[0],"common","both")
            for mode,name,view,cap,arms in formal.tasks(slot,"strict"):
                names=formal.sources(None,name,view,mode)
                self.assertEqual(names,both[(mode=="flow")::2])
                self.assertEqual(len(names),3)
                self.assertTrue(set(arms)==set(P.STRICT))
            self.assertEqual(len(formal.listjobs("strict")),352)
            self.assertEqual(len(formal.listjobs("main")),416)

    def test_ambiguity(self):
        self.assertEqual(len(recovery.certificate()),12)
        for key in P.PLANS:
            for method in uniqueness.construct,uniqueness.conduction:
                d,w,B,A=method(key)
                self.assertLess(abs(A@w).max(),1.e-9)
                self.assertGreater(d["response_gap"],1.e-5)
                self.assertGreaterEqual(d["response_ambiguity_rank"],4)
                for q in (w,np.zeros_like(w),w*.7):
                    a=max(np.linalg.norm(B@q+B@w),np.linalg.norm(B@q-B@w))/4.
                    self.assertGreaterEqual(a+1.e-14,d["min_max_rmse"])

    def test_value(self):
        x=torch.randn(28,75)
        y=torch.randn(28,16)
        p=torch.stack([y,-y,torch.zeros_like(y)],1)
        v=pilots.target(x,y,p)
        self.assertEqual(int(v.max(1).indices.sum()),0)
        model=pilots.Decision(3)
        z=x.clone()
        z[:,16:]+=torch.randn_like(z[:,16:])
        torch.testing.assert_close(model(z),model(x[:,:16]))
        torch.testing.assert_close(model(x+3.),model(x))
        torch.testing.assert_close(model(x*3.),model(x))
        U=laws.dct()
        a,b=x[:,:16],y
        diff=((b*b)-(a-b)**2).sum(1)
        torch.testing.assert_close(modalcheck.value(a@U,b@U).sum(1),diff,atol=1.e-5,rtol=1.e-5)

class Models(unittest.TestCase):
    def test_decomposition(self):
        torch.manual_seed(7745)
        x=torch.randn(322,75)
        y=torch.randn(322,16)
        g=retarded.joint([(x,y)])
        for name in P.PLANS:
            plan=reader.geometry(name)
            maps=retarded.decompose(plan,g).double()
            self.assertLess(float(maps.sum(1).abs().max()),1.e-6)
            for i,m in enumerate(retarded.split(plan)):
                a=retarded.conditional(g,m)
                b=retarded.conditional(g,~m)
                torch.testing.assert_close(maps[0]-maps[2*i+2],a+b,rtol=1.e-5,atol=1.e-6)
                torch.testing.assert_close(maps[2*i+1],a-b,rtol=1.e-5,atol=1.e-6)
                self.assertFalse(bool(a[~m].any()))
            for arm,sign in (("Causal",1),("Reverse",-1)):
                f,w=innovation.increments(plan,g[:75,:75],arm)
                dt=sign*(plan[:,2,None]-plan[None,:,2])
                self.assertFalse(bool(w[dt>=0].any()))

    def test_reconstruction(self):
        torch.manual_seed(456)
        a=torch.randn(170,75)
        b=torch.randn(170,16)
        for n in P.PLANS:
            for arm in P.NEURAL:
                with self.subTest(layout=n,arm=arm):
                    net=reader.make(n,arm,dict(fit=[(a,b)])).eval()
                    state=dict(weights=formal.tocpu(net.state_dict()),
                               buffers=formal.tocpu(dict(net.named_buffers())))
                    copy=predict.rebuild(n,arm,state,"cpu")
                    x=torch.randn(4,75)
                    with torch.no_grad():
                        t=net(x)
                        torch.testing.assert_close(copy(x),t)
                        torch.testing.assert_close(copy(x[:1]),t[:1],rtol=2.e-5,atol=2.e-6)
                        p,c,f,s=modalcheck.features(net,x)
                        self.assertEqual(f.shape,(4,16,16))
                        self.assertTrue(torch.isfinite(f).all())
                        r=modalcheck.features(net,x*3+2.)
                        torch.testing.assert_close(p*s*3,r[0]*r[3],atol=2.e-5,rtol=.001)
                        out=modalcheck.features(net,torch.zeros_like(x))
                        self.assertTrue(all(torch.isfinite(v).all()for v in out))

    def test_statistics(self):
        x=np.random.default_rng(2307).normal(size=(21,16))
        p=np.stack([x]*8)
        for sign in (1,-1):
            r=mechanism.signed_metrics(p*sign,x)
            self.assertAlmostEqual(r["gain"],sign*100)
            self.assertAlmostEqual(r["phase_cos"],sign)
            self.assertAlmostEqual(sum(v for k,v in r.items()if k.endswith("_net")),100 if sign==1 else -300)
        self.assertAlmostEqual(mechanism.classify(p,np.ones_like(p),x)["brier"],0.)
        y=x.reshape(3,7,16)
        self.assertEqual(recovery.temporal(np.stack([y]*8),y)["peak_shift"],0)
        self.assertAlmostEqual(recovery.temporal(np.stack([y]*8),y)["weighted_phase_cos"],1.)

if __name__=="__main__":unittest.main()
