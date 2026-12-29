import unittest
import torch
from .aperture_reader import Chord
from .aperture_source import WIDTH
from .choice import LENGTH,POLICY,build,objective,features,FIELDS
from .choice_fit import strata,values,Calibrated,Support,evaluate
from .frontier_policy import OFFSET,L


def sample():
    torch.manual_seed(615728)
    y=torch.randn(36,WIDTH)
    y[:,27]=torch.arange(36)%3
    y[:,28]=.15
    return y


class TestChoice(unittest.TestCase):
    def test_no_information(self):
        q=sample()[:,:LENGTH].clone()
        a=features(q)
        self.assertEqual(a.shape,(len(q),FIELDS))
        r=q.clone()
        r[:,:27]=-.8*r[:,:27]+.4
        torch.testing.assert_close(a,features(r),atol=.0001,rtol=.0001)
        r[:,:27]=3.
        self.assertTrue(torch.isfinite(features(r)).all())
        self.assertEqual(len(strata("cpu")),1290240)

    def test_rewards(self):
        u=sample()
        q=Calibrated(Chord("FullSlope"),Support("SplitRoot"))
        z=values(u,torch.arange(len(u))%4,q)
        y=z[:,30:36]
        p=torch.triu_indices(6,6,1)
        self.assertTrue(torch.all((y[:,p[0]]-y[:,p[1]]).abs()<=z[:,OFFSET:OFFSET+L]+.00001))
        h=u.clone()
        h[:,29:]=torch.nan
        models={}
        for k in POLICY:
            net=models[k]=build(k)
            loss=objective(net,z)
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()for p in net.parameters()))
            self.assertTrue(torch.equal(net(h[:,:29]),net(z[:,:29])))
        r=evaluate(q,models,torch.tensor([2,3,4]),[("test",14,u[u[:,27]==2])])
        self.assertEqual(len(r),len(POLICY)+7)
        self.assertLess(abs(r[-1]["error"]-r[-3]["error"]),1.e-6)
