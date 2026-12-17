from unittest import TestCase
import numpy as np
from .hxldc_operator import spatial,driver_fit,predict,wall_channels


def sample():
    rng=np.random.default_rng(451)
    q=rng.random((12,2))
    idx=np.array([np.arange(i%2,12,2) for i in range(12)])
    d=dict(q=q[idx],x=rng.random((12,10,8)),xm=np.ones((12,10),bool),
           y=rng.random((12,6,2)),w=np.ones((12,6))/6)
    z=dict(q=rng.random((3,7,2)),x=rng.random((3,10,8)),xm=np.ones((3,10),bool),
           ay=rng.random((3,1,2)),aq=rng.random((3,1,2)))
    return d,z


class HxLdcTest(TestCase):
    def test_no_self_object(self):
        s,z=sample()
        _,_,a=driver_fit(s,z)
        s['y'][2]+=1.e2
        _,_,b=driver_fit(s,z)
        np.testing.assert_allclose(a[:,2],b[:,2],atol=1.e-9)

    def test_block(self):
        s,z=sample()
        q,_,_=driver_fit(s,z)
        for reflect in (True,False):
            m,w=spatial(q,q,0,True,reflect)
            self.assertEqual(m.shape,(30,12,12))
            for g in np.array_split(np.argsort(q[:,0]),3):
                self.assertTrue(np.all(m[:,g][:,:,g]==0.))
            np.testing.assert_allclose(m.sum(2),1.,atol=1.e-8)
            np.testing.assert_allclose(w.sum(2),1.,atol=1.e-8)

    def test_budget(self):
        s,z=sample()
        n=dict(predict(s,z,0))
        m=dict(predict(s,z,0,True))
        for key,v in n.items():
            np.testing.assert_allclose(v,m[key+'_none'],atol=1.e-9)
        with self.assertRaises(ValueError):
            list(predict(s,dict(z,y=z['ay']),0))

    def test_radius(self):
        s,z=sample()
        s['q'][:]=.5
        s['q'][0,0]=[.5,1.0002]
        s['y'][0,0,1]=0.
        self.assertEqual(wall_channels(s,np.array([[.5,1.],[.5,.96]])).tolist(),
                         [[False,True],[False,False]])
        s['q'][1,0]=[1.,1.]
        self.assertFalse(wall_channels(s,z['q'][0]).any())
