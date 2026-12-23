import unittest
import numpy as np
from . import interval as I


class Adversarial(unittest.TestCase):
    def test_exact(self):
        # A row determines b0. b1 is unconstrained inside a residual disk.
        A=np.array([[1.,0.,0.]])
        H=np.array([[1.,3.,4.],[1.,0.,0.]])
        x=np.array([[-.6],[+.6]])
        center,w,r,err=I.intervals(A,H,x)
        np.testing.assert_allclose(center,np.repeat(x,2,axis=1))
        np.testing.assert_allclose(w,[[4.,0.],[4.,0.]])
        self.assertLess(err,1.e-14)
        with self.assertRaises(ValueError):I.intervals(A,H,2.*x)
        with self.assertRaises(ValueError):I.shared_observations([(np.vstack([A,A]),H)])

    def test_range(self):
        # Identical positive measurements compatible with opposite signs
        # and zero radius under each *known* law.
        M=np.array([[[5.,2.]], [[-3.,2.]]])
        W=np.zeros_like(M)
        m,r,e=I.envelope(M,W)
        np.testing.assert_allclose(m,[[1.,2.]])
        np.testing.assert_allclose(r,[[4.,0.]])
        np.testing.assert_allclose(e,0.)
        for q in [-3.,1.,2.,17.]:
            np.testing.assert_allclose(np.abs(M-q).max(0),r+abs(q-m))

    def test_nesting(self):
        for plan in I.HISTORY[1:]:
            for kind in I.CASES:
                t=I.nested(kind,plan,12)
                self.assertEqual(t["full"]["rank"],[75]*4)
                self.assertLess(t["full"]["error"],1.e-8)
                self.assertLess(t["max_nesting_defect"],1.e-8)
                self.assertTrue((np.array(t["median_reduction"])>0).all())
                self.assertTrue((np.array(t["sign_resolved"])>=0).all())
                self.assertGreater(t["pilot"]["exterior_rms"][0],0.)



class Decisions(unittest.TestCase):
    def test_gain(self):
        from . import uncertainty as U
        rng=np.random.default_rng(16419)
        a,m,r=rng.normal(size=(3,100))
        r=abs(r)
        vals=m[None]+r[None]*np.linspace(-1,1,37)[:,None]
        q=U.audit(a,m,r)
        gain=abs(vals)-abs(vals-a)
        np.testing.assert_allclose(q["gain"],gain.min(0),atol=1.e-14)
        np.testing.assert_allclose(q["robust"],abs(vals-a).max(0))
        np.testing.assert_array_equal(q["uniform"],np.sign(a)*m-r>abs(a)/2)
        best=np.sign(m)*np.maximum(abs(m)-r,0.)
        np.testing.assert_allclose(U.audit(best,m,r)["gain"],q["optimal_gain"])

    def test_witness(self):
        from . import uncertainty as U
        for name in I.HISTORY[1:]:
            x=U.live(name,"cpu")
            self.assertEqual(x.shape,(3*256,75))
            data=U.answers(name)
            self.assertEqual(len(data),3)
            for m,r in data:
                out=U.summarize(np.zeros((len(m),5)),m,r)
                self.assertEqual(len(out),5)
                for row in out:
                    self.assertEqual(row["no_harm"],1.)
                    self.assertEqual(row["certified_coverage"],0.)
                    self.assertEqual(row["coverage"],0.)
                    self.assertIsNone(row["certified_fraction"])
