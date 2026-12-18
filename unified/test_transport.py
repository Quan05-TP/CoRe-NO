"""Pure numpy fixtures for pooled calibration and transport. No data access."""
from __future__ import annotations

import unittest
from copy import deepcopy

import numpy as np

from . import loggain, transport


ARMS = ('Transport','LogGain','LocalKernel','Band','Unrestricted','Bootstrap',
        'Fixed','FixedTwo')


def sample(seed,n,channels=2,sites=32,labels=True):
    """Two compatible bands plus context, with a learnable spatial gain."""
    rng = np.random.default_rng(seed)
    q = rng.uniform(.04,.96,(n,sites,2))
    w = rng.uniform(.2,1.,(n,sites))
    w /= w.sum(1,keepdims=True)
    shape = (n,sites,channels)
    b = rng.uniform(1.,2.,shape)
    c = b+rng.normal(0,.06,shape)
    d,h = rng.normal(0,.07,(2,*shape))
    f = np.stack((b+d,b,c,b-.15,b-h,c+h),axis=-1)
    increments = np.stack((d,h,d,h),axis=-1)+rng.normal(0,.01,(*shape,4))
    context = np.concatenate((increments,np.abs(increments)),axis=-1)
    out = dict(q=q,w=w,f=f,context=context)
    if labels:
        distance = np.max(abs(q-.5),axis=2)
        out['y'] = b*np.exp(.24+.14*distance[...,None])
    return out


def scale(p,factor):
    out = dict(p,f=p['f']*factor)
    if 'y' in p:
        out['y'] = p['y']*factor
    if 'context' in p:
        out['context'] = p['context']*np.repeat([factor,abs(factor)],4)
    return out


def select(p,index):
    return {k:v[index] for k,v in p.items()}


def same_state(test,left,right):
    test.assertEqual(set(left),set(right))
    for key,a in left.items():
        b = right[key]
        if isinstance(a,dict):
            same_state(test,a,b)
        elif isinstance(a,np.ndarray):
            np.testing.assert_allclose(a,b,rtol=1.e-8,atol=1.e-10)
        else:
            test.assertEqual(a,b)


class SharedTransportTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.parts = [sample(31,32),sample(99,40)]
        cls.query = sample(121,6,sites=19,labels=False)
        cls.anchor = loggain.fit(cls.parts)
        cls.states = {arm:transport.train(cls.parts,arm,19) for arm in ARMS}

    def predictors(self):
        yield 'anchor',loggain.predict,self.anchor
        for arm,state in self.states.items():
            yield arm,transport.predict,state

    def test_pooled_state_does_not_depend_on_part_boundaries_or_names(self):
        joined = {k:np.concatenate([p[k] for p in self.parts]) for k in self.parts[0]}
        # Keep the same object order and move the source boundary. No source
        # identifiers may select a different head or modify the coefficients.
        split = [dict(select(joined,slice(None,9)),task='decoy-a'),
                 dict(select(joined,slice(9,None)),task='decoy-b')]
        self.assertGreater(np.linalg.norm(self.anchor['beta']),1.e-4)
        self.assertGreater(np.linalg.norm(self.states['Transport']['beta']),1.e-4)
        same_state(self,self.anchor,loggain.fit(split))
        same_state(self,self.anchor,loggain.fit([joined]))
        for arm,state in self.states.items():
            with self.subTest(arm=arm):
                same_state(self,state,transport.train(split,arm,19))
                if 'anchor' in state:
                    same_state(self,self.anchor,state['anchor'])
        np.testing.assert_array_equal(loggain.predict(self.anchor,self.query),
                                      transport.predict(self.states['LogGain'],self.query))

    def test_new_object_does_not_use_batch_neighbors_or_mutate_state(self):
        q = self.query
        ids = [4,1,1,0,5,3,2]
        corrupted = deepcopy(q)
        corrupted['f'][1:] *= -1000.
        corrupted['context'][1:] = 0.
        corrupted['q'][1:] = .5
        for name,predict,state in self.predictors():
            with self.subTest(arm=name):
                saved = deepcopy(state)
                y = predict(state,q)
                self.assertEqual(y.shape,q['f'].shape[:-1])
                self.assertTrue(np.isfinite(y).all())
                np.testing.assert_allclose(predict(state,select(q,ids)),y[ids],rtol=2.e-6)
                np.testing.assert_allclose(predict(state,select(q,slice(0,1))),y[:1],rtol=2.e-6)
                np.testing.assert_allclose(predict(state,corrupted)[0],y[0],rtol=2.e-6)
                np.testing.assert_allclose(predict(state,dict(q,task='unseen')),y,rtol=2.e-6)
                same_state(self,saved,state)

    def test_channel_sharing_and_reordered_sites(self):
        p = self.query
        q = dict(p,f=p['f'][:,:,::-1],context=p['context'][:,:,::-1])
        rev = {k:v[:,::-1] for k,v in p.items()}
        for name,predict,state in self.predictors():
            with self.subTest(arm=name):
                y = predict(state,p)
                np.testing.assert_allclose(predict(state,q),y[:,:,::-1],rtol=2.e-6)
                np.testing.assert_allclose(predict(state,rev),y[:,::-1],rtol=2.e-6)
                one = dict(p,f=p['f'][:,:,:1],context=p['context'][:,:,:1])
                np.testing.assert_allclose(predict(state,one),y[:,:,:1],rtol=2.e-6)

    def test_scale_equivariance(self):
        # Positive changes of units hold for all heads, including the local
        # kernel. Its signed kernel coordinates need not be odd under reversal.
        for name,predict,state in self.predictors():
            with self.subTest(arm=name):
                y = predict(state,self.query)
                for factor in (.125,3.75):
                    z = predict(state,scale(self.query,factor))
                    np.testing.assert_allclose(z,factor*y,rtol=3.e-6,atol=1.e-7)
                if name!='LocalKernel':
                    z = predict(state,scale(self.query,-2.))
                    np.testing.assert_allclose(z,-2*y,rtol=3.e-6,atol=1.e-7)
        scaled = [scale(p,4.) for p in self.parts]
        same_state(self,loggain.fit(scaled),self.anchor)
        same_state(self,transport.train(scaled,'Transport',19),self.states['Transport'])

    def test_refuse_target_labels_including_placeholders(self):
        for name,predict,state in self.predictors():
            for y in (None,np.zeros(self.query['f'].shape[:-1])):
                with self.subTest(arm=name),self.assertRaises(ValueError):
                    predict(state,dict(self.query,y=y))

    def test_disabled_transport_zero_and_missing_context(self):
        p = {k:v for k,v in self.query.items() if k!='context'}
        zero = scale(p,0.)
        # Identical estimates have no increments. The learned transport must
        # defer to its pooled anchor in that limit.
        flat = dict(p,f=np.repeat(p['f'][...,:1],6,axis=-1))
        want = loggain.predict(self.anchor,flat)
        _,_,_,gate = transport.terms(flat)
        self.assertFalse(gate.any())
        for name,predict,state in self.predictors():
            with self.subTest(arm=name):
                self.assertFalse(predict(state,zero).any())
                self.assertTrue(np.isfinite(predict(state,p)).all())
                if 'anchor' in state:
                    np.testing.assert_allclose(predict(state,flat),want,rtol=1.e-6)


if __name__=='__main__':
    unittest.main()
