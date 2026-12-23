import unittest
import numpy as np
from . import pairbound as P

class PairTests(unittest.TestCase):
    def test_two_worlds(self):
        x=np.array([[3.,1.],[3.,1.]])
        y=np.array([[1.,-2.],[-1.,2.]])
        for k in P.COORDS:
            close,curve,edges,neighbor,d=P.profile(x,y,np.arange(2),k,{},[0.,.01])
            np.testing.assert_array_equal(neighbor,[1,0])
            np.testing.assert_array_equal(d,[0.,0.])
            np.testing.assert_allclose([c["fraction"]for c in curve],1.)
            self.assertAlmostEqual(edges[0]["gap"],2*np.sqrt(2.5))
            self.assertEqual(close["severe_fraction"],1.)

    def test_gain_and_bias(self):
        x=np.array([[1.,-1.],[7.,3.]])
        y=np.array([[1.,-2.],[-2.,4.]])
        def take(k):
            return P.profile(x,y,np.arange(2),k,{},[0.])[1][0]["fraction"]
        self.assertEqual(take("physical"),0.)
        self.assertAlmostEqual(take("standardized"),2./3)
        self.assertEqual(P.world(np.zeros((2,4)),y,"physical")[2][0],1.e-8)

    def test_odd_cycle(self):
        i,j=np.triu_indices(3,1)
        low,z,up=P.dual(i,j,np.ones(3),np.ones(3))
        self.assertAlmostEqual(low,1.5)
        self.assertAlmostEqual(up,1.5)
        np.testing.assert_allclose(z,.5)

    def test_check_certificates(self):
        rng=np.random.default_rng(759362)
        x=rng.normal(size=(54,75))
        y=rng.normal(size=(54,16))
        group=np.repeat(np.arange(9),6)
        x[0]=1.e-40*x[1]
        x[2]=x[7]
        for k in P.COORDS:
            a,b,c,nn,rr=P.profile(x,y,group,k,{})
            self.assertEqual(b[0]["edges"],1)
            self.assertTrue((group!=group[nn]).all())
            for level,g in zip(P.LEVELS,b):
                v=[z for z in c if z["radius"]==level]
                spent=np.zeros(len(x))
                bound=0.
                for z in v:
                    i,j=z["i"],z["j"]
                    self.assertNotEqual(group[i],group[j])
                    self.assertLessEqual(z["threshold"],level)
                    spent[i]+=z["dual"]/z["capacity_i"]
                    spent[j]+=z["dual"]/z["capacity_j"]
                    bound+=z["gap"]*z["dual"]
                self.assertLessEqual(spent.max(),1.)
                self.assertAlmostEqual(bound/len(x),g["lower"])
                self.assertLessEqual(g["lower"],g["packing_upper"]+1.e-9)

    def test_realizability(self):
        rng=np.random.default_rng(241523)
        x=rng.normal(size=(10,75))
        y=rng.normal(size=(10,16))
        x[0]=0.
        for k in P.COORDS:
            a,t,r,s=P.world(x,y,k)
            i,j,eps,h,w,q=P.pairs(x,y,np.arange(len(x)),k)
            z=a[i]+(a[j]-a[i])*(r[i]/(r[i]+r[j]))[:,None]
            for p in (i,j):
                self.assertTrue((P.magnitude(z-a[p])<=eps*r[p]+1.e-12).all())
            # Any field prediction at the intersection obeys the gap.
            pred=rng.normal(size=(len(i),16))
            self.assertTrue((P.magnitude(pred-t[i])+P.magnitude(pred-t[j])>=h-1.e-9).all())

    def test_nearest_tie_break(self):
        a,b=np.triu_indices(5,1)
        n,k=P.nearest(a,b,np.ones(len(a)),5)
        np.testing.assert_array_equal(n,[1,0,0,0,0])
        np.testing.assert_array_equal(k,[0,0,1,2,3])

    def test_decisions(self):
        y=np.ones((2,16))
        p=y.copy()
        p[1]*=-1.
        near=np.array([1,0])
        cal=np.zeros((2,6))
        cal[:,0]=(.9,.1)
        full=P.decision(y,p,cal,near,np.zeros(2),{})[-1]
        self.assertEqual(full['rank'],1.)
        self.assertEqual(full["gain"],0.)
        self.assertEqual(full["release"],50.)
        self.assertEqual(full["disagree"],1.)

if __name__=="__main__":unittest.main()
