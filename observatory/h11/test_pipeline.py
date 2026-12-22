"""Small manufactured checks only. Does not open any target fields."""
import unittest
from unittest.mock import patch
import numpy as np
import torch
from . import infer,train,model,prepare,score,seal
from observatory import inputs


class Pipeline(unittest.TestCase):
    def setUp(self):
        self.rng=np.random.default_rng(259)
        self.sites=np.stack([np.argwhere(inputs.panel.MASK)]*6)
        torch.manual_seed(11)

    def test_balance(self):
        jobs=[(t,a,s) for s in range(8) for t,a in train.jobs(s)]
        self.assertEqual(len(jobs),192)
        self.assertEqual(len(set(jobs)),192)
        for i in range(24):
            self.assertEqual(len({list(train.jobs(s))[i][1] for s in range(8)}),8)

    def test_support(self):
        bank=torch.randn(384,15)
        val=torch.randn(48,15)
        r=model.support(bank,val,torch.vstack([val,torch.full((1,15),100.)]))
        self.assertEqual(int((r<=1.).sum()),44)
        self.assertGreater(float(r[-1]),1.)
        v=torch.ones(49,2,100)
        self.assertEqual(int(model.guarded(v,v*0.,r).sum()),44*200)

    def test_predict(self):
        n=14
        r=self.rng
        c=dict(layouts=self.sites,z=r.normal(size=(6,480,5,15)).astype("f4"),
               prior=r.normal(size=(6,480,2,100)).astype("f4"),y=r.normal(size=(6,480,2,100)))
        for a in prepare.ARMS:
            c[a]=r.integers(6,size=480)
        q=dict(z=r.normal(size=(n*4,5,15)).astype("f4"),
               layout=r.integers(4,size=n*4),SpectralProbe=r.normal(size=(n*4,2,100)).astype("f4"))
        with patch.object(infer,"arr",torch.as_tensor), torch.no_grad():
            test,cal=infer.support(c,q)
            values,ratio,truth=infer.tensor_inputs(c,q,test,cal)
            self.assertEqual(len(truth),192)
            for name in model.ARMS:
                m=model.Reader(name,self.sites)
                data,diag=infer.outputs(m,values,ratio,True,name=="full")
                self.assertEqual(data["Updated"].shape,(192+4*n,2,100))
                self.assertTrue(data["Updated"].isfinite().all())
                if name=="full":
                    bounds=infer.widths(data,diag,truth,np.ones((4*n,1,1)))
                    self.assertEqual(bounds["model"].shape,(4*n,100))
                    self.assertTrue((bounds["model"]>0).all())
                a,_=infer.outputs(m,values,ratio,False)
                torch.testing.assert_close(a["Guard"],values[2])

    def test_summary(self):
        y=self.rng.normal(size=(14,2,100))
        exact=np.broadcast_to(y,(8,14,2,100))
        e,k=score.evaluate(exact,y)
        self.assertEqual(k["skill"],100.)
        self.assertEqual(e["center"].max(),0.)
        z=exact.copy()
        z[:,:,1,score.DEEP]+=1
        self.assertAlmostEqual(score.evaluate(z,y)[0]["center"].mean(),.5)
        self.assertAlmostEqual(score.evaluate(z,y)[0]["deep"].mean(),1.)
        g={t:[str(i%5) for i in range(n)] for t,n in seal.N.items()}
        names=set(score.BASE)|{"full.NoDirection"}|{a+"."+s for s in ("Selected","Updated","Guard") for a in model.ARMS}
        rng=self.rng
        data={(key,p,t):{a:rng.random((8,n)) for a in names} for key in infer.BUDGETS
              for p in prepare.ARMS for t,n in seal.N.items()}
        r,m,l=score.compare(data,g,draws=24)
        self.assertEqual((len(r),len(m),len(l)),(296,148,5))


if __name__=="__main__":
    unittest.main()
