"""Small, deterministic, no-data checks for the support-only study."""
import unittest
from .compare import np,run,unseen
from .patches import simplex,fit_mixture,regions,candidates,project
from .kernel import system
from .split import evaluate,fit,predictors


def fixture():
    rng=np.random.default_rng(19)
    x=rng.normal(size=(13,12,8))
    x[...,:2]=rng.random((1,12,2))
    q=np.broadcast_to(rng.random((1,9,2)),(13,9,2)).copy()
    d=dict(x=x,q=q,xm=np.ones(x.shape[:2],bool),w=np.ones((13,9))/9,
           sy=rng.random((13,32,1)))
    s={k:v[:8].copy() for k,v in d.items()}
    z={k:v[8:].copy() for k,v in d.items()}
    s['y']=rng.normal(size=(8,9,2))
    return s,z


class TestFieldCV(unittest.TestCase):
    def test_duplicate_candidates(self):
        E=np.ones((48,16,48,2))
        phi=regions(np.random.default_rng(11).random((16,48,2)))
        for name in ('project','stack'):
            W=fit_mixture(E,np.ones((16,48))/48,phi,name)
            np.testing.assert_allclose(W,1./48,atol=1.e-10)
        np.testing.assert_allclose(simplex(np.ones((3,4,2))*1.e16),1./3)

    def test_groups_and_budget(self):
        s,z=fixture()
        labels=s['y'].copy()
        for d in (s,z):d['sy'][:,1::2]=np.nan
        for fn,methods in [(evaluate,['split','stack','global']), (run,['project','channel'])]:
            def scores():
                return {k:v for k,v,m in fn(s,z,16,methods)}
            first=scores()
            for d in (s,z):d['sy'][:,1::2]=1.e20
            for k,v in scores().items():
                self.assertTrue(np.isfinite(v).all())
                np.testing.assert_allclose(first[k],v)
            with self.assertRaises(ValueError):
                list(fn(s,dict(z,y=labels),16,methods))
        np.testing.assert_array_equal(s['y'],labels)

    def test_constant_reproduction(self):
        s,z=fixture()
        s['y'][:]=[1.,5.]
        for k,v,m in evaluate(s,z,0,['split','global','per_channel','stack']):
            np.testing.assert_allclose(v,np.broadcast_to([1.,5.],v.shape))

    def test_omitted_sites(self):
        s,z=fixture()
        F=project(s,s['q'],s['y'],True)
        s['y'][:,2]=1.e4
        G=project(s,s['q'],s['y'],True)
        np.testing.assert_allclose(F[:,:,:,2],G[:,:,:,2])
        q=s['q'].copy()
        s,z,_,_=unseen(s,z,None,None)
        self.assertLess(s['q'].shape[1],q.shape[1])
        A=set(map(tuple,s['q'][0]))
        self.assertFalse(A.intersection(map(tuple,z['q'][z['w']>0])))

    def test_press_diagonal_and_rows(self):
        s,z=fixture()
        for _,G,H,l in candidates(s,z,0):
            lo,p=system(G,H,l)
            np.testing.assert_allclose(lo.diagonal(),0.)
            np.testing.assert_allclose(lo.sum(1),1.,atol=1.e-9)
            np.testing.assert_allclose(p.sum(1),1.,atol=1.e-9)
        z['x'][0,0,0]+=.01
        self.assertFalse(any(k.startswith('func') for k,*_ in candidates(s,z,0)))

    def test_feasible_start(self):
        rng=np.random.default_rng(23)
        b=rng.normal(size=(3,12,4,2))
        p=rng.normal(size=(3,4,12,4,2))
        target=rng.normal(size=(12,4,2))
        w=np.ones((12,4))/4
        def score(name):
            X=predictors(b,p,name=='split')
            Y=np.einsum('kbnc,kc->bnc',X,fit(b,p,target,w,name))
            return np.mean((target-Y)**2,axis=(0,1))
        for a in ('split','stack'):
            self.assertTrue(np.all(score(a)<=score('per_channel')+1.e-9))


if __name__=='__main__':
    unittest.main()
