"""Identity checks for a conditional linear response and its controls."""
from unittest import TestCase

import torch

from . import runner as rr
from . import lift, propagate
from .test_response import sample


def forcing():
    d=sample(36,14)
    x=d['x']
    x[:,:,0]=0
    x[:,:,1]=torch.arange(10)/9
    a=torch.linspace(-1,1,len(x))
    x[:,:,2]=a[:,None]*torch.sin(x[:,:,1]*torch.pi)
    d['y']=a[:,None,None]*(.9+.1*d['q'][:,:,:1]).expand(-1,-1,4)-.25
    d.update(ymean=torch.full((len(x),4),.25),ystd=torch.ones(len(x),4))
    return d


class TestLift(TestCase):
    def test_drive(self):
        d=forcing()
        self.assertEqual(lift.excitation(d).tolist(),[True]+[False]*5)
        self.assertFalse(lift.excitation(dict(d,y=torch.ones_like(d['y']))).any())

    def test_conditional_superposition(self):
        d=forcing()
        net=rr.Fit(d,'Propagate')
        self.assertTrue(net.coordinates.enabled)
        def field(v):
            pub=rr.visible(d)
            x=pub['x'].clone()
            x[:,:,2]=v
            return rr.predict(net,dict(pub,x=x))+.25
        a=d['x'][:,:,2]
        b=torch.cos(4*d['x'][:,:,1])
        torch.testing.assert_close(field(.3*a-.9*b),.3*field(a)-.9*field(b),atol=4.e-5,rtol=1.e-4)
        torch.testing.assert_close(field(a*0),torch.zeros_like(d['y']))

    def test_exchangeable(self):
        d=forcing()
        net=rr.Fit(d,'Propagate')
        x=rr.visible(d)
        p=torch.randperm(x['x'].shape[1])
        y=rr.predict(net,x)
        z=rr.predict(net,dict(x,x=x['x'][:,p],xm=x['xm'][:,p]),batch=5)
        torch.testing.assert_close(y,z,rtol=1.e-4,atol=4.e-5)
        with self.assertRaises(ValueError):
            net.encode(d)

    def test_matched_state(self):
        d=forcing()
        counts=[]
        for arm in ('JointModes','Propagate','NoTrend','ModeOnly'):
            result,net=rr.run(d,d,'mock',arm,13,.03,max_steps=2)
            counts.append(result['params'])
            twin=rr.Fit(d,arm)
            twin.load_state_dict(net.state_dict(),strict=True)
            torch.testing.assert_close(rr.predict(net,rr.visible(d)),rr.predict(twin,rr.visible(d)))
        self.assertEqual(counts,[counts[0]]*3+[0])
        self.assertGreater(counts[0],0)

    def test_unsigned(self):
        d=sample()
        model=rr.Fit(d,'Propagate')
        self.assertFalse(model.coordinates.enabled)
        self.assertTrue(torch.isfinite(rr.predict(model,rr.visible(d))).all())
