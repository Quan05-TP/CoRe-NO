"""CPU-only external flow checks. No archive or withheld labels required."""
import io
import unittest

import numpy as np
import torch

from atlas import episodes
from . import data, flow, runner


def _cylinder():
    rng = np.random.default_rng(404)
    rows = []
    for i in range(10):
        theta = np.linspace(0,2*np.pi,20+i,endpoint=False)
        y = np.linspace(.04,.96,11)
        x = np.zeros((len(theta)+len(y),8),'f')
        x[:len(y),1] = y
        x[:len(y),2] = 1.
        x[:len(y),4] = (1+.02*i)*4*y*(1-y)
        x[len(y):,0] = .18+.025*np.cos(theta)
        x[len(y):,1] = .41+.11*np.sin(theta)
        x[len(y):,3] = 1.
        x[:,6:8] = [.05,i/10.]
        q = rng.uniform([.24,.12],[.62,.85],(13,2)).astype('f')
        target = np.stack([4*q[:,1]*(1-q[:,1]),.1*np.sin(q[:,1]*10)],-1)
        rows.append(dict(x=x,q=q,y=target,w=np.ones(len(q),'f'),
                         sx=np.zeros((0,2),'f'),sy=np.zeros((0,1),'f')))
    stats = episodes.scales(rows[:8])
    return data._packed(rows[:8],stats,'cpu'),data._packed(rows[8:],stats,'cpu')


def _air():
    from .test_experts import _fixture
    train,val,_ = _fixture('AR')
    for d in (train,val):
        d['x'][...,3:5] = torch.tensor([42.,5.])
        d['q'][:,:,0] = torch.linspace(.4,.55,d['q'].size(1))
        d['q'][:,:,1] = .51
    return train,val


class TestFlow(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_all_replay(self):
        for task,make in [('CY',_cylinder),('AR',_air)]:
            train,val = make()
            for arm in flow.VARIANTS:
                with self.subTest(task=task,arm=arm):
                    result,fit = runner.run(train,val,task,arm,13,seconds=10.,batch=2,
                                            max_steps=2,matched=1)
                    self.assertTrue(np.isfinite(result['errors']).all())
                    self.assertEqual(result['steps'],0 if arm in ('FlowPotential','FlowRidge') else 2)
                    cache = fit.cache(train)
                    self.assertTrue(all(len(v)==len(train['x']) for v in cache.values()))
                    snap = io.BytesIO()
                    torch.save(fit.state_dict(),snap)
                    snap.seek(0)
                    other = runner.Fit(train,arm)
                    other.load_state_dict(torch.load(snap,weights_only=True),strict=True)
                    d = runner.visible(val)
                    y = runner.predict(other,d)
                    torch.testing.assert_close(y,runner.predict(fit,d))
                    self.assertEqual(y.shape,val['y'].shape)
                    if task=='CY':
                        self.assertFalse(y[...,2:].any())
                    sub = dict(d,q=d['q'][:,::2],w=d['w'][:,::2])
                    torch.testing.assert_close(y[:,::2],runner.predict(fit,sub),rtol=2.e-5,atol=2.e-5)

    def test_geometry_and_inflow(self):
        train,val = _cylinder()
        d = runner.visible(train)
        x = d['x'].double()
        center,diam = flow._circle(x[...,:2],x[...,3]==1)
        torch.testing.assert_close(center,center.new_tensor([.18,.41]).expand_as(center))
        torch.testing.assert_close(diam,diam.new_tensor([.05,.22]).expand_as(diam))
        net = flow.Flow(train,'FlowPotential')
        ref = net(net.encode(d))
        # No artificial signal from padding or ordering of cylinder-wall samples.
        junk = d['x'].masked_fill(~d['xm'][...,None],float('nan'))
        rev = dict(d,x=junk.flip(1),xm=d['xm'].flip(1))
        torch.testing.assert_close(net(net.encode(rev)),ref)
        doubled = d['x'].clone()
        doubled[...,4:6] *= 2.
        scaled = net(net.encode(dict(d,x=doubled)))
        torch.testing.assert_close(scaled*net.sd+net.mu,2*(ref*net.sd+net.mu))

    def test_wake_ablation(self):
        for make in (_air,_cylinder):
            train,val = make()
            d = runner.visible(val)
            a = flow.Flow(train).encode(d)
            b = flow.Flow(train,'FlowStraight').encode(d)
            torch.testing.assert_close(a['base'],b['base'])
            self.assertFalse(torch.equal(a['features'],b['features']))

    def test_external_only(self):
        train,val = _cylinder()
        net = flow.Flow(train)
        d = runner.visible(val)
        for bad in (val,dict(d,sx=torch.zeros(2,1,2)),dict(d,sy=torch.zeros(2,1,32)),
                    dict(d,group=torch.ones(2)),dict(d,ctx=torch.ones(2,32))):
            with self.assertRaises(ValueError):
                net.encode(bad)
        with self.assertRaises(ValueError):
            net(dict(net.encode(d),y=val['y']))
        # Targets and their local statistics never initialize the predictor.
        z = net(net.encode(d))
        z2 = net(net.encode(dict(d,ymean=torch.randn_like(d['ymean']),
                                 ystd=torch.randn_like(d['ystd']))))
        torch.testing.assert_close(z,z2)


if __name__=='__main__':
    unittest.main()
