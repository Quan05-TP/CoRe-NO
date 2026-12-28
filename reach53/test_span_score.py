import unittest
from .span_score import *
from .span_blind import DECISIONS


class TimeScore(unittest.TestCase):
    def test_cost_index(self):
        rng=np.random.default_rng(231)
        y=rng.normal(size=(100,16))
        p=rng.normal(size=(100,5,16))
        d=rng.integers(0,5,(100,len(DECISIONS)))
        x=costs(y,p,d)
        for i in range(len(DECISIONS)):
            np.testing.assert_allclose(x[:,i],metrics(y-p[np.arange(len(y)),d[:,i]]))
        np.testing.assert_allclose(x[:,-3],metrics(y[:,None,:]-p).mean(1))
        self.assertTrue(np.all(x[:,-2]<=x[:,0]))
        np.testing.assert_allclose(x[:,-1],metrics(y))

    def test_units(self):
        a=np.arange(120)
        data=dict(layout=a%6,pitch=(a//6)%2*2+1,unit=a//12)
        v,c=aggregate(data,np.ones((120,2)))
        np.testing.assert_equal(v[:,:,0],c)
        self.assertEqual(c.sum(),120)
        self.assertEqual(c.shape,(10,6))
        self.assertEqual(c.max(),2)

    def test_compare(self):
        rng=np.random.default_rng(13)
        v=2.+.05*rng.random((8,19,len(READERS),len(ACTIONS),3))
        v[:,:,:,-1]=1.
        v[:,:,0,0]=.8
        v[:,:,0,1]=.9
        v[:,:,0,ACTIONS.index("Fixed")]=1.2
        w=rng.multinomial(19,np.ones(19)/19,size=10000)
        a=list(compare(v,w))
        self.assertEqual(len(a),12)
        self.assertEqual(a[0]["competitor"],"Robust")
        self.assertAlmostEqual(a[0]["excess"],-.1)
        self.assertAlmostEqual(a[1]["excess"],-.4)
        self.assertTrue(a[0]["success"] and a[1]["success"] and a[2]["success"])
        v[:3,:,0,0]=.91
        self.assertFalse(next(compare(v,w))["success"])

    def test_envelope(self):
        v=np.array([[[1.,0.,3.],[1.,3.,0.]]]*8)
        w=np.array([[2,0],[0,2],[1,1]])
        d=resample(v,np.ones((8,2)),w)
        self.assertGreater(d["upper"],.9)
        self.assertEqual(d["wins"],8)
        self.assertFalse(d["success"])
