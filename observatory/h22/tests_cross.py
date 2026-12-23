import unittest
import numpy as np
from . import crosswave as C,bank as B,blocks

class Interventions(unittest.TestCase):
    def test_step(self):
        import torch
        from ..h19 import wave
        torch.set_num_threads(1)
        p,q,r=np.random.default_rng(87636).uniform(-1,1,(3,3,20,20)).astype('f4')
        r=.05+.38*np.abs(r)
        for first in (True,False):
            actual=np.empty_like(p)
            for t in range(3):C.step(q[t],p[t],actual[t],r[t],first)
            ans=wave.reference(*map(torch.from_numpy,(p,q,r)),first)
            np.testing.assert_allclose(actual,ans.numpy(),atol=1.e-6)
    def test_identity(self):
        for layer in (False,True):
            fields,f=C.simulate(40309,layer,n=80)
            np.testing.assert_array_equal(fields[::2,0],fields[1::2,0])
            self.assertTrue(np.all(np.linalg.norm(fields[::2,-1]-fields[1::2,-1],axis=(1,2))>0))
            x,d=C.project(fields)
            np.testing.assert_array_equal(d[:,B.CENTER],x[:,124:])
            np.testing.assert_array_equal(x[:,124:],np.diff(fields[:,-2:,8:12,8:12],axis=1).reshape(4,-1))
            a=fields.copy()
            a[:,-2:]=np.random.default_rng(4).standard_normal(a[:,-2:].shape)
            a[:,:,5:15,5:15]*=10
            np.testing.assert_array_equal(C.project(a)[0][:,:124],x[:,:124])
            self.assertTrue(0<=f<=3)
    def test_temporal_refinement(self):
        for layer in (False,True):
            a,f=C.simulate(701,layer,n=100)
            b,g=C.simulate(701,layer,n=100,refine=3)
            u,v=[np.diff(x[:,-2:,8:12,8:12],axis=1)for x in [a,b]]
            self.assertLess(np.linalg.norm(u-v)/np.linalg.norm(v),.035)
    def test_separation(self):
        for k in (0,1,2,3):self.assertNotEqual(blocks.fold(k),"fit")
        with self.assertRaises(ValueError):blocks.access(None,"bumps","confirm")
