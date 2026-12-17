from unittest import TestCase
from .hxldc_center import np, panel, evaluate, conventional, center
from .hxldc_challenge import partition, half
from .block_legacy import controls


def examples():
    rng=np.random.default_rng(123)
    x=rng.uniform(size=(23,12,5))
    x[:,:,:2]=x[0,:,:2]
    q=rng.uniform(size=(48,2))
    q[:24,0]*=.2
    q[24:,0]=.8+.2*q[24:,0]
    t=dict(panel(x[:19],q),y=rng.normal(size=(19,48,2)))
    z=panel(x[19:],rng.uniform(.3,.7,(450,2)))
    return t,z


class CenterTest(TestCase):
    def test_hash_order_and_disjoint(self):
        groups=np.asarray([str(i) for i in range(200)])
        a,b=partition(groups)
        c,d=partition(groups[::-1])
        self.assertFalse(set(a)&set(b))
        self.assertEqual((len(a),len(b)),(96,58))
        self.assertEqual(list(groups[a]),list(groups[::-1][c]))
        self.assertEqual(list(groups[b]),list(groups[::-1][d]))

    def test_half(self):
        t,z=examples()
        for axis in (0,1):
            for upper in (True,False):
                for layout in ('fixed','complement'):
                    support,query,take=half(t,z,30203,axis,upper,layout)
                    self.assertEqual(len(take),128)
                    self.assertFalse(center(support['q']).any())
                    self.assertTrue(center(query['q']).all())
                    self.assertTrue(((support['q'][...,axis]>=.5)!=upper).all())
                    self.assertTrue(((query['q'][...,axis]>=.5)==upper).all())

    def test_no_labels(self):
        t,z=examples()
        for name in ('y','aq','ay'):
            with self.assertRaises(ValueError):
                list(evaluate(t,dict(z,**{name:np.ones(4)}),0))

    def test_legacy(self):
        t,z=examples()
        for layout in ('fixed','complement'):
            s,query,_=half(t,z,30203,0,True,layout)
            before={m:p for m,p,_ in controls(s,query,0)}
            for m,p,_ in conventional(s,query):
                np.testing.assert_allclose(before[m],p,atol=1.e-10,rtol=1.e-10)
