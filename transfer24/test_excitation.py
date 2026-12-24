import unittest
import numpy as np

from . import resonance as R, excitation as E


class Excitation(unittest.TestCase):
    def test_derivatives(self):
        u = R.stimuli(54309,4,(3,))[0]
        c = np.linspace(100.,550.,len(u))
        k = np.array([1.,25.,0.,64.])
        for mode in R.B.MODES:
            for edge in (0,1,2):
                z,j = E.fast(u,c,mode,edge,k,fit_drag=True)
                self.assertEqual(j.shape,(len(u),11,91))
                a = u.reshape(len(u),-1)
                v = R.initial(u,np.ones(u.shape[:2]))
                for i in range(len(u)):
                    mat = R.kernels(c[i],k[i],R.plan(mode),edge).reshape(91,-1)
                    np.testing.assert_allclose(z[i],mat@v[i].ravel(),atol=1.e-11)
                p = np.column_stack([a,c,k])
                delta = 1.e-5
                for i in range(p.shape[1]):
                    q = p.copy()
                    q[:,i] += delta
                    b = E.fast(q[:,:9].reshape(u.shape),q[:,9],mode,edge,q[:,10],get_jac=False)
                    np.testing.assert_allclose((b-z)/delta,j[:,i],atol=2.e-6)

    def test_inverse(self):
        mode = "Twelve"
        x = R.stimuli(765,3,(3,))[0]
        c,k = np.array([108.,306.,489.]),np.array([2.,35.,60.])
        y = E.fast(x,c,mode,damping=k,get_jac=False)
        z,p,l,t = E.joint(y[:,:75],x+.2,c+1.,mode,fit_drag=True)
        np.testing.assert_allclose(z,y,atol=1.e-7)
        np.testing.assert_allclose(p[:,9:],np.stack([c,k],1),atol=1.e-5)
        with self.assertRaises(ValueError):
            E.joint(y,x,c,mode)

    def test_dictionary(self):
        k = R.kernels(498.,16.,R.plan("Thermal1Now")[:75],2)
        a = E.dictionary(10)
        q = R.initial(a[:,None],np.ones((len(a),1)))
        z = E.sample(k,10)
        for j in (0,17,120,299):
            v = k.reshape(75,-1)@q[j].ravel()
            np.testing.assert_allclose(v,z[j],atol=1.e-13)
        indices = np.array([0,17,64,208])
        for rule in ("unit","profile","match"):
            ids = E.greedy(z[indices],z,1,rule)
            np.testing.assert_array_equal(ids[:,0],indices)


if __name__=="__main__":
    unittest.main()
