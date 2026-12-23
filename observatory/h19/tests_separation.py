import unittest
import numpy as np
from importlib.util import find_spec
from . import separation as S,uncertainty as U


class Certificate(unittest.TestCase):
    def test_lower_support(self):
        # Two balls centered at [3,0], [0,3]. Neither coordinate can
        # guarantee a positive gain. A joint positive action can.
        c=np.array([[[3.,0.],[0.,3.]]])
        f=np.stack([np.eye(2)]*2)
        r=np.ones((1,2))
        self.assertEqual(float(S.screening(c,r,f).sum()),0.)
        a=np.array([[1.,1.]])
        b=S.gains(a,c,r,f)
        self.assertAlmostEqual(float(b[0]),2.-np.sqrt(2.))
        worst=c[0]-np.sqrt(.5)
        reduced=np.mean(worst**2-(worst-a)**2,axis=1)
        np.testing.assert_allclose(reduced,b[0])

    @unittest.skipIf(find_spec("clarabel")is None,"optional oracle bound solver")
    def test_projection(self):
        c=np.array([[3.,0.],[0.,3.]])
        f=np.stack([np.eye(2)]*2)
        r=np.ones(2)
        a,b,h=S.project(c,r,f)
        np.testing.assert_allclose(a,1.5-np.sqrt(.5),atol=1.e-7)
        self.assertAlmostEqual(b,h)
        # With larger uncertainty 0 belongs to the convex hull.
        a,b,h=S.project(c,2.5*r,f)
        self.assertLess(h,1.e-13)
        self.assertLess(b,1.e-13)
        for _,_,_,x,laws in S.examples():
            q=S.solve(laws,x[:6])
            self.assertLess(q["max_gap"],1.e-7)

    def test_direct(self):
        # Construct an attainable response for each worst support value
        # directly in the original modal coefficients.
        rng=np.random.default_rng(4511)
        for plan,kind,dt,x,laws in S.examples():
            x=x[:12]
            c,r,F=S.sections(laws,x)
            j=np.array([e[0]for e in U.PANELS]).tolist().index(kind)
            if dt==.0125:j+=1
            m,w=U.answers(plan)[j]
            mu=c.sum(2)*.25
            rad=np.linalg.norm(F.sum(1)*.25,axis=-1)*r
            np.testing.assert_allclose((mu+rad).max(1),m[:len(x)]+w[:len(x)],atol=1.e-9)
            np.testing.assert_allclose((mu-rad).min(1),m[:len(x)]-w[:len(x)],atol=1.e-9)
            a=.01*rng.normal(size=(len(x),16))
            exact=[]
            for A,H in laws:
                Q,N,rank=S.I.coordinates(A)
                b=x@Q.T
                d=(a@H)@N
                d=d/np.linalg.norm(d,axis=1,keepdims=True)
                v=b-np.maximum(0.,1.-(b*b).sum(1,keepdims=True))**.5*d
                np.testing.assert_allclose(np.linalg.norm(v,axis=1),1.,atol=1.e-8)
                np.testing.assert_allclose(v@A.T,x,atol=1.e-8)
                y=v@H.T
                exact.append((y*y-(y-a)**2).mean(-1))
            np.testing.assert_allclose(S.gains(a,c,r,F),np.min(exact,0),atol=1.e-10)

    def test_replay(self):
        from unittest.mock import patch
        a=np.zeros((1,2,8,len(U.PANELS)*U.SIZE,4,16),dtype="f4")
        a[0,0,:,1:20,0]=.0003
        a[:,:,:,:,1:3]=1.
        methods=("Symbol.Joint",)
        with patch.object(S,"subset",return_value=methods):
            rows=S.results(a,methods)
            self.assertEqual(len(rows),2*8*len(U.PANELS)*4)
            self.assertEqual(rows[0]["active"],19./U.SIZE)
            self.assertAlmostEqual(rows[0]["mean"],rows[8]["mean"])
            self.assertEqual(rows[-1]["active"],0.)
