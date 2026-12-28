import unittest
from .array_score import *
from .array_blind import back
from .array_plan import table,FIXED,public
from .source import INDEX
import torch


class ScoreArray(unittest.TestCase):
    def test_back(self):
        rows=[]
        for j,g in enumerate(GAPS):
            z=table(g)[0]
            v=z@np.array([1.,100.,10000.])
            rows.append(v)
        x=torch.tensor(np.stack(rows),dtype=torch.float32)
        c=torch.cat((x[:,:48],torch.arange(3.)[:,None],torch.ones(3,1)),1)
        out=back(c,x[:,48:])
        for j,l in enumerate(FIXED):
            values=[a+100*b+10000*t for t in l.times()for a,b in l.xy()]
            np.testing.assert_array_equal(out[j,:75].numpy(),values)
            self.assertEqual(out[j,75].item(),INDEX[l,0])

    def test_costs(self):
        rng=np.random.default_rng(952)
        p=rng.normal(size=(42,K,16))
        y=rng.normal(size=(42,16))
        orders=rng.integers(0,K,size=(42,len(CHOICES)))
        v=losses(y,p,orders)
        for j in range(len(CHOICES)):
            np.testing.assert_allclose(v[:,j],metrics(y-p[np.arange(42),orders[:,j]]))
        np.testing.assert_allclose(v[:,POLICIES.index("Back")],metrics(y-p[:,0]))
        np.testing.assert_allclose(v[:,-3],metrics(y[:,None]-p).mean(1))
        np.testing.assert_allclose(v[:,-1],metrics(y))
        self.assertTrue(np.all(v[:,-2]<=v[:,0]))

    def test_pairing(self):
        n=6
        v=np.ones((8,n,len(LEARNERS),len(ARMS),len(POLICIES),3))
        v[:,:,0,0,0,:]=.6
        v[:,:,0,0,POLICIES.index("Gain"),:]=.7
        v[:,:,0,0,POLICIES.index("Back"),:]=.95
        v[:,:,0,0,POLICIES.index("Fixed"),:]=.82
        v[:,:,1,1,0,:]=1.2
        r=np.ones((8,n,len(ALL),3))*.81
        w=np.random.default_rng(143).multinomial(n,np.ones(n)/n,100)
        a=[d for d in compare(v,r,w)if d["metric"]=="mixed"]
        self.assertEqual(a[0]["rival_name"],"Gain")
        self.assertTrue(a[0]["success"])
        self.assertAlmostEqual(a[0]["excess"],-.1)
        self.assertAlmostEqual(a[1]["excess"],-.22)
        self.assertAlmostEqual(a[2]["excess"],-.35)
        self.assertFalse(a[4]["success"])
        self.assertAlmostEqual(a[-1]["excess"],-.21)
        self.assertAlmostEqual(a[-2]["excess"],.14)

    def test_units(self):
        d=np.arange(144)
        public=np.zeros((len(d),50))
        public[:,48]=d%3
        q=dict(public=public,unit=d//12)
        f,c=cluster(q,d//3%2)
        v=f(np.ones(len(d)))
        self.assertEqual(v.shape,(12,6))
        self.assertEqual(c["gap14"],[4,5])
        self.assertTrue((v==2).all())
