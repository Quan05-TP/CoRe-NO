"""Invariance, matched-budget schedule and small end-to-end regression tests."""
import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace

import torch
from atlas.episodes import Stream, reveal, uniform
from response.batch import train_batch
from response.model import ResponseOperator, paired_weights, pair_residual, driver_weights
from response.plans import row, plan
from response.run import execute, verify
from response.test_score import _fixtures


class ResponseChecks(unittest.TestCase):
    def test_intercept_and_driver_contrast(self):
        def make(x):
            v = torch.tensor(x).float().view(-1,1,1).expand(-1,3,8)
            return dict(x=v,xm=torch.ones(v.shape[:2],dtype=torch.bool))
        q, s = make([0.,.5]), make([-1.,0.,1.])
        a = driver_weights(q,s)
        torch.testing.assert_close(a.sum(1),torch.ones(2))
        torch.testing.assert_close(a@torch.tensor([1.,2.,3.]),torch.tensor([2.,2.5]),atol=.003,rtol=0.)
        torch.testing.assert_close(driver_weights(q,make([1.,1.,1.])),torch.ones_like(a)/3.)

    def test_driver_selection_uses_only_support_labels(self):
        t = torch.linspace(-1.,1.,16)
        x = t.view(-1,1,1).expand(-1,2,8)
        sb = dict(x=x,xm=torch.ones(x.shape[:2],dtype=torch.bool),
                  q=torch.zeros(16,2,2),w=torch.full((16,2),.5))
        labels = t.square().view(-1,1,1).expand(-1,2,4)
        q = dict(x=x[:5],xm=sb['xm'][:5],support=(sb,labels,None))
        weights, blend = driver_weights(q,sb,True)
        torch.testing.assert_close(weights.sum(1),torch.ones(5))
        self.assertLess(blend.item(),.1)
        self.assertLess(((weights@t.square())-t[:5].square()).abs().max().item(),.03)
        perm = torch.randperm(len(t))
        other = {k:v[perm] for k,v in sb.items()}
        alt, mix = driver_weights(dict(q,support=(other,labels[perm],None)),other,True)
        torch.testing.assert_close(weights[:,perm],alt,rtol=.002,atol=.001)
        torch.testing.assert_close(blend,mix,rtol=.005,atol=.001)

    def test_direction(self):
        x = torch.tensor([[-1.],[1.]])
        q = torch.zeros(2, 1, 2)
        y = x[:, None]
        a = paired_weights(x, x)
        r = pair_residual(a, q, q, torch.ones(2,1), y)
        self.assertGreater(r[1,0,0].item(), .90)
        flipped = pair_residual(a, q, q, torch.ones(2,1), y.flip(0))
        torch.testing.assert_close(r,-flipped)
        torch.testing.assert_close(a.sum(1),torch.ones(2))
        big = torch.randn(64, 8)
        big[0] *= 1.e4
        torch.testing.assert_close(paired_weights(big[:2],big).sum(1),torch.ones(2))

    def test_sensor_masks_and_tiles(self):
        with tempfile.TemporaryDirectory() as p:
            root=Path(p)
            _fixtures(root,'CY',16,70)
            streams=Stream(root,('CY',),torch.device('cpu'))
            r=row('HX','Response',7,'transfer',domains=['CY'],targets=['HX'])
            b,y,sy,mask,_=train_batch(streams,r,0)
            model=ResponseOperator(width=32)
            z=reveal(b,sy,mask)
            o=model(z)['mean']
            nested = model.nested(b,sy,[mask,torch.ones_like(mask)])
            torch.testing.assert_close(nested[0]['mean'],o)
            torch.testing.assert_close(nested[1]['mean'],model(reveal(b,sy,torch.ones_like(mask)))['mean'])
            poisoned=dict(z,sy=z['sy'].masked_fill(~mask[...,None],float('nan')))
            torch.testing.assert_close(o,model(poisoned)['mean'])
            blank=reveal(b,sy,uniform(sy,0))
            a=model(blank)['mean']
            torch.testing.assert_close(a,model(dict(blank,sy=sy*100.))['mean'])
            parts=[model(dict(z,q=b['q'][:,i:i+1],w=b['w'][:,i:i+1]))['mean'] for i in (0,1)]
            torch.testing.assert_close(o,torch.cat(parts,1),rtol=5.e-4,atol=1.e-4)
            o.square().mean().backward()
            for p in model.parameters():
                if p.grad is not None:self.assertTrue(torch.isfinite(p.grad).all())

    def test_interpolation(self):
        q = torch.tensor([[[0.,0.],[.0002,.0003]]])
        value = torch.tensor([[[2.],[-3.]]])
        actual = pair_residual(torch.ones(1,1),q,q,torch.ones(1,2),value)
        torch.testing.assert_close(actual,value)

    def test_plan(self):
        jobs=verify(plan('cluster'))
        self.assertEqual(len(jobs),660)
        for j in jobs:
            if j['track']=='transfer':
                self.assertFalse(set(j['targets'])&set(j['domains']))
        self.assertEqual(sum(r['budget']=='steps' for r in jobs),100)
        self.assertEqual(plan('local')['evaluation'],'validation')
        with self.assertRaises(ValueError):
            verify(dict(plan('local'), rows=jobs[:1]*2))

    def test_full_synthetic_freeze(self):
        with tempfile.TemporaryDirectory() as f:
            root=Path(f)/'data'
            out=Path(f)/'runs'
            for t,k in [('AR',32),('HX',0)]:
                _fixtures(root,t,k,70)
                (root/t/'provenance.json').write_text('{}')
            opts=dict(budget='steps',seconds=120,steps=2,val_cases=1,checks=1,batch_size=2)
            rows=[row('AR',m,7,**opts) for m in ('Response','TNP')]
            rows += [row('HX',m,7,'transfer',domains=['AR'],targets=['HX'],**opts)
                     for m in ('Response','Unpaired','PairAttention')]
            rows += [row('HX',m,7,'transfer',domains=['AR'],targets=['HX'],
                         seconds=120,batch_size=2,val_cases=1,checks=1)
                     for m in ('DriverRidge','DriverPRESS')]
            args=SimpleNamespace(root=root,out=out,gpus=0,node=0,nodes=1)
            execute(args,dict(version=1,evaluation='frozen',rows=rows))
            self.assertEqual(len(json.loads((out/'freeze.json').read_text())['weights']),7)
            self.assertTrue((out/'report'/'comparisons.csv').is_file())
            self.assertTrue((out/'finished.json').is_file())
            with self.assertRaises(FileExistsError):
                execute(args,dict(version=1,evaluation='frozen',rows=rows))


if __name__=='__main__':
    torch.set_num_threads(1)
    unittest.main()
