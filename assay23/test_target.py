"""Check the physical loss estimator, held-in reliability, axes and schedule."""
import unittest
import numpy as np
import torch
from observatory.h15.source import norm
from observatory.h22 import bank, supply
from . import target as G, bench as L, worker as W, recipe as R


def fake(n=64):
    gen=torch.Generator().manual_seed(25631)
    d=dict(fit=[],dev=[],cal=[],aux={})
    for i in range(16):
        x=torch.randn((n,75),generator=gen)
        x=x*torch.randn(n,1,generator=gen).exp()+i*.13
        if i>=10:x[1::2,8:16]=x[::2,:8]
        v=torch.randn((n,500),generator=gen)*.1
        y=v[:,bank.CENTER].contiguous()
        if i>=6:d["aux"][i]=v
        d["fit"].append((x,y))
        d["dev"].append((x[:n//2],y[:n//2]))
        d["cal"].append((x[-n//2:],y[-n//2:]))
    return d


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def test_packed(self):
        d=fake()
        records=G.train_rows(d)
        a,b,n=L.bundle(records)
        (z,y,s),cnt=L.F.bundle(records,12,"Physical")
        torch.testing.assert_close(a,z)
        torch.testing.assert_close(b,y)
        self.assertEqual(n,cnt)
        for k,((x,t),r,unit,yy) in enumerate(zip(d["fit"],a.split(n),s.split(n),y.split(n))):
            guess=torch.randn_like(t,requires_grad=True)
            truth=G.exact(guess*unit-t).mean()/G.exact(t).mean()
            estimate=(G.exact(guess-yy[:,:16])*yy[:,-1:]).mean()
            torch.testing.assert_close(truth,estimate,rtol=2.e-6,atol=1.e-6)
            output=[torch.autograd.grad(v,guess)[0]for v in (truth,estimate)]
            torch.testing.assert_close(*output,rtol=2.e-6,atol=1.e-6)
        self.assertTrue(G.exact(torch.zeros(8,16)).eq(0.).all())

    def test_law_selection(self):
        d=fake()
        for mode in bank.MODES:
            for arm in G.RULES:
                m,loss=G.create(arm,mode,d,64,h=48,k=12,depth=2)
                a,b,n=L.bundle(G.train_rows(d))
                ids=supply.draw(n,64,torch.Generator().manual_seed(249),6)
                z=a[ids]
                y=b[ids]
                if isinstance(m,G.Receiver):
                    self.assertEqual(m.weight.shape,(10,2))
                    v=m.anchor(z)
                    self.assertTrue((v>=0.).all()and (v<=1.000001).all())
                    torch.testing.assert_close(m.anchor(z[:1]),v[:1],atol=2.e-5,rtol=.0001)
                torch.testing.assert_close(m(z)[:1],m(z[:1]),atol=1.e-5,rtol=.0002)
                l=loss(m,z,y)
                l.backward()
                self.assertTrue(l.isfinite())
                self.assertTrue(all(t.grad is None or t.grad.isfinite().all() for t in m.parameters()))

    def test_cal(self):
        d=fake()
        x,y=d["cal"][7]
        y=y+.5
        q,a=d["cal"][3]
        good=W.calibrate(x,y,y.clone(),q,a)
        torch.testing.assert_close(good[:,0],torch.ones_like(good[:,0]))
        torch.testing.assert_close(good[:,1],torch.ones_like(good[:,1]))
        ref=W.calibrate(x,y,-y,q,a)
        torch.testing.assert_close(ref[:,0],torch.zeros_like(ref[:,0]))
        torch.testing.assert_close(ref[:,1],-torch.ones_like(ref[:,1]))
        zero=W.calibrate(x,y,y*0.,q,a*0.)
        torch.testing.assert_close(zero,torch.zeros_like(zero))
        np.testing.assert_allclose(W.calibrate(x,y,y+.01,q,a)[:1],
                 W.calibrate(x,y,y+.01,q[:1],a[:1]),atol=1.e-6,rtol=.001)
        for k in [1,2,4,8]:
            batches=[list(W.schedule(R.plan(),i,k))for i in range(k)]
            self.assertEqual(sorted(x for batch in batches for x in batch),sorted(R.plan()))
            self.assertEqual(len(set(R.plan())),2*(len(R.JOBS)+len(L.NEURAL)*len(R.SEEDS)))
            self.assertTrue(all(len(set(x[2]for x in b if x[2]))==len(R.SEEDS)//k for b in batches))
        self.assertTrue(all(k in R.ALL for k in R.CONTROL))
        self.assertEqual(len(set(R.ALL)),len(R.ALL))
        self.assertIn(R.PRIMARY,L.NEURAL)

    def test_fixed(self):
        d=fake(32)
        m,s,r=L.fit("MLP",bank.MODES[0],d,1357,cap=100.,fixed=16,limit=16)
        self.assertEqual(r["chosen"],16)
        for k,v in m.state_dict().items():torch.testing.assert_close(s[k],v)
        broken=dict(r)
        broken["checks"]=[t.copy()for t in r["checks"]]
        broken["checks"][0][1]=101.
        with self.assertRaises(ValueError):R.verify_fit(broken)


if __name__=="__main__":unittest.main()
