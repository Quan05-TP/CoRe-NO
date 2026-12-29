import unittest
import numpy as np
import torch

from . import horizon_stats as hs,horizon_reduce as hr
from .frontier_score import (DESIGN,compare,PICKS,CHOICES,POLICIES,FAMILIES,CONTRAST,
                             PANELS,PRNG,POLICY,TRAINED)
from .horizon_forecast import shape,LINEAR


class Boundary(unittest.TestCase):
    def test_alignment(self):
        self.assertEqual((PICKS[0],TRAINED[0]),("Exchange","Resolvent"))
        self.assertEqual(len(DESIGN.readers),len(set(DESIGN.readers)))
        self.assertEqual(len(POLICIES),len(set(POLICIES)))
        self.assertEqual(len(DESIGN.readers),38)
        self.assertEqual(len(POLICIES),33)
        self.assertEqual(shape("Jump",DESIGN),(3,2700,6,16))
        self.assertEqual(shape("Plume",DESIGN),(3,2400,6,16))
        self.assertEqual(8*(len(TRAINED)+2*len(POLICY)),368)
        self.assertEqual(len(PANELS)*(16*len(TRAINED)+len(LINEAR)),1990)

    def test_comparison(self):
        for which in hs.VIEWS:
            labels,c=compare(which)
            self.assertNotIn(labels[0],c["Envelope"])
            self.assertNotIn("Hindsight",c["Envelope"])
            x=np.ones((5,26,len(labels),2))
            x[:,:,0]=.98
            if which=="decision":x[:,:,-1]=.5
            a=list(hs.summary(x,which,compare,PANELS,FAMILIES,CONTRAST))
            z=next(k for k in a if k["panel"]=="Macro" and k["reference"]=="Envelope")
            self.assertAlmostEqual(z["gain_pc"],2.)
            self.assertEqual(z["wins"],8)
            self.assertTrue(z["passed"])
            self.assertEqual(len(list(hs.scores(x,which,compare,PANELS,FAMILIES,CONTRAST))),len(labels)*9)

    def test_cost_curve(self):
        rng=np.random.default_rng(PRNG)
        n=10
        y=rng.normal(size=(n,16))
        f=rng.normal(size=(3,n,6,len(DESIGN.readers),16))
        f[:,:,:,DESIGN.readers.index("Zero")]=0.
        idx=rng.integers(0,6,(3,n,len(CHOICES)))
        idx[:,:,CHOICES.index("Even")]=0
        z=hr.costs(torch.tensor(y),torch.tensor(f),idx,DESIGN.readers,CHOICES,PICKS)
        np.testing.assert_array_equal(z["reader"][:,:,0,0],z["policy"][:,:,0])
        np.testing.assert_array_equal(z["reader"][:,:,1,0],z["full"][:,:,0,0])
        self.assertEqual(z["policy"].shape,(3,n,len(POLICIES),2))
        for k in ("full","reader","policy","freq"):z[k]=np.stack([z[k]]*8)
        part=hs.collapse(z,np.arange(n),"decision")
        draw=hs.design(31,PRNG,count=8,sizes={"X":n})
        q=hs.risk(draw,"X",part,[2],"cpu",policies=POLICIES)
        self.assertEqual(q.shape,(40,len(POLICIES),2))
