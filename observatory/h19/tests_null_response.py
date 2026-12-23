import unittest
import numpy as np
from . import null_response as Q


class Noise(unittest.TestCase):
    def test_ball(self):
        A=np.eye(3)
        H=A[:1]
        x=np.array([[1.,3.,4.],[0.,.6,0.],[2.,0.,0.]])
        y=Q.closest(A,H,x)
        np.testing.assert_allclose(y,np.array([[0.,.6,.8],[0.,.6,0.],[0.,0.,0.]]),atol=1.e-14)
        np.testing.assert_array_equal(Q.closest(A,A,x),0.)
        np.testing.assert_array_equal(Q.closest(0.*A,H,x),0.)

    def test_dual(self):
        # Support-function lower bound on the distance of the best
        # zero-response explanation. The residual unit direction
        # realizes the separating plane at a nonzero distance.
        for name,kind,dt,x,laws in Q.S.examples():
            x=x[:27]
            for A,H in laws:
                b=Q.closest(A,H,x)
                r=x-b@A.T
                d=np.linalg.norm(r,axis=1)
                n=r/np.maximum(d[:,None],1.e-10)
                v=n@A
                u=v-v@np.linalg.pinv(H,rcond=1.e-13)@H
                lower=np.maximum(0.,(n*x).sum(1)-np.linalg.norm(u,axis=1))
                np.testing.assert_allclose(d,lower,atol=3.e-8,rtol=1.e-6)
                self.assertLess(np.linalg.norm(b,axis=1).max(),1.+1.e-10)
                self.assertLess(abs(b@H.T).max(),1.e-10)
