import unittest
import numpy as np
from .rim_invert import (bayes,compile,condition,projection,predict,
                          data,dipole,points,MANIFOLD)
from .rim_plan import GAPS,LAYOUTS,K,STRIDES,axes,slots,rings,CORE,PRIMARY


class TestRim(unittest.TestCase):
    def test_coverage(self):
        v=axes()
        assert v["perm"].shape==(24,8,25)
        x=np.random.default_rng(1).normal(size=(13,5,225))
        for i,g in enumerate(GAPS):
            assert len({tuple(sorted(u))for u in rings(g)})==K
            for j,l in enumerate(rings(g)):
                p=np.asarray(l)
                assert np.all(np.max(np.abs(p+.5),axis=-1)>=1.5+g)
                assert not set(l).intersection(CORE)
                assert len(np.unique(slots()[i,j]))==25
                for s in STRIDES:
                    y=data([(g,j,s)],x)
                    v1=x.copy()
                    valid=np.zeros((5,225),bool)
                    valid[4+np.array([-2*s,-s,0])[:,None],slots()[i,j]]=True
                    assert valid.sum()==75
                    v1[:,~valid]=1.e5
                    np.testing.assert_array_equal(y,data([(g,j,s)],v1))
                    pos,t=points(g,j,s)
                    if j<2:
                        h=PRIMARY[4*i+2*j+s-1].view()
                        np.testing.assert_allclose(pos[:75],h[:,:2])
                        np.testing.assert_allclose(t[:75],h[:,2])

    def test_mirror(self):
        a=np.random.default_rng(9383).normal(size=(10,16))
        y=dipole(a,4)
        np.testing.assert_allclose(y[:,::-1],-y)
        L=projection()[0]
        np.testing.assert_allclose(a@L,y@L,atol=1.e-7)
        np.testing.assert_allclose((a-y)@L,0.,atol=1.e-7)
        np.testing.assert_allclose(projection().sum(0),np.eye(16),atol=1.e-12)

    def test_affine(self):
        h=compile(14,2,1)
        v=bayes(h)
        assert len(v)==3
        x=np.random.default_rng(29).normal(size=(18,75))
        y=predict(x,h)
        z=predict(3.-2.*x,h)
        for k in MANIFOLD:
            np.testing.assert_allclose(z[k],-2.*y[k],atol=1.e-9)
        tag,q,ld,h,post,v=h
        assert np.linalg.eigvalsh(post).min()>-1.e-8
        np.testing.assert_allclose(q.sum(-1),0.,atol=1.e-8)
        np.testing.assert_allclose(h.sum(-1),0.,atol=1.e-8)
        assert np.min(np.linalg.eigvalsh(v-post))>-1.e-8
        np.testing.assert_allclose(np.swapaxes(post,-1,-2),post,atol=1.e-9)

    def test_orthogonal(self):
        # No covariance with a target implies no conditional reduction.
        q,ld,h,post,v=condition(np.eye(107)[None],75)
        np.testing.assert_allclose(h,0.)
        np.testing.assert_allclose(post,v)
        np.testing.assert_allclose(post[0],2.*np.eye(16))
