import unittest
import numpy as np
import torch
from .horizon_reduce import costs,READERS,CHOICES,POLICIES,N,PICKS,NAMES,loss


class Paired(unittest.TestCase):
    def test_indices(self):
        rng=np.random.default_rng(437966)
        y=rng.normal(size=(41,16))
        z=rng.normal(size=(3,len(y),6,len(READERS),16))
        z[:,:,:,READERS.index("Zero")]=0
        o=rng.integers(6,size=(3,len(y),len(CHOICES)))
        for i,name in enumerate(NAMES):o[:,:,CHOICES.index(name)]=i
        s=costs(torch.from_numpy(y),torch.from_numpy(z),o)
        expected=loss(z-y[None,:,None,None])[:,:,:,:,:2]
        np.testing.assert_allclose(s["full"],expected,rtol=1.e-12)
        for j in range(3):
            for i,key in enumerate(PICKS):
                q=o[j,:,CHOICES.index(key)]
                w=s["reader"][j,:,i]
                np.testing.assert_allclose(w,expected[j,np.arange(len(y)),q])
            actions=o[j,:,0]
            errs=expected[j,:,:,0]
            avg=errs.mean(0)[actions].mean(0)
            np.testing.assert_allclose(s["policy"][j,:,POLICIES.index("Matched")].mean(0),avg)
            np.testing.assert_allclose(s["policy"][j,:,-1,0],errs[:,:,0].min(1))
