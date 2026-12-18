"""Pure torch fixtures for fixed-sensor classical interpolation."""
from __future__ import annotations

import io
import unittest
from unittest.mock import patch

import torch

from . import classical as c


def _data(n=42,sparse=False,seed=31):
    random = torch.Generator().manual_seed(seed)
    ij = torch.linspace(-1,1,20)
    x,y = torch.meshgrid(ij,ij,indexing='ij')
    core = torch.zeros(20,20,dtype=torch.bool)
    core[5:15,5:15] = True
    mask = ~core
    if sparse:
        ids = mask.flatten().nonzero().flatten()
        mask.flatten()[ids[torch.randperm(300,generator=random)[75:]]] = False
    z = torch.randn(n,4,1,1,generator=random)
    field = z[:,0]+z[:,1]*x+z[:,2]*y+z[:,3]*x*y
    packet = torch.stack((field*mask,mask.expand_as(field),mask.expand_as(field)),1)
    return packet,field[:,core]


class AnalyticTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_prediction_shape_isolation_and_torch_replay(self):
        for sparse in (True,False):
            x,y = _data(sparse=sparse)
            q,_ = _data(7,sparse,seed=638)
            # Match a fixed source layout and set private fields to NaN.
            q[:,1:] = x[0,1:]
            q[:,0].masked_fill_(q[:,1]==0,float('nan'))
            for arm in c.ARMS:
                with self.subTest(arm=arm,sparse=sparse):
                    model = c.fit(arm,x,y)
                    expected = model.predict(q)
                    self.assertEqual(expected.dtype,torch.float32)
                    self.assertEqual(expected.shape,(7,100))
                    self.assertTrue(expected.isfinite().all())
                    self.assertGreater(model.params,0)
                    torch.testing.assert_close(expected[:2],model.predict(q[:2]))
                    swapped = q.clone()
                    swapped[2:,0] = 991.
                    torch.testing.assert_close(expected[:2],model.predict(swapped)[:2])
                    buf = io.BytesIO()
                    torch.save(model,buf)
                    buf.seek(0)
                    replay = torch.load(buf,map_location='cpu',weights_only=False)
                    torch.testing.assert_close(replay.predict(q),expected)
                    self.assertEqual(replay.choice,model.choice)

    def test_harmonic_mean_and_low_rank_recovery(self):
        x,y = _data()
        q,v = _data(11,seed=43)
        torch.testing.assert_close(c.fit('Harmonic',x,y).predict(q),v,atol=5.e-6,rtol=5.e-6)
        torch.testing.assert_close(c.fit('Mean',x,y).predict(q),y.mean(0).expand_as(v))
        for arm in ('Ridge','POD'):
            model = c.fit(arm,x,y)
            self.assertLess((model.predict(q)-v).square().mean().sqrt(),1.e-4)
        for arm in ('Ridge','KRR','GP','POD'):
            truth = torch.linspace(-4.,2.,100).expand_as(y)
            pred = c.fit(arm,x,truth).predict(q)
            torch.testing.assert_close(pred,truth[:len(q)],rtol=1.e-5,atol=1.e-5)

    def test_train_only_three_folds(self):
        x,y = _data(27,sparse=True)
        x[:,0,0,0] = 0.
        first = x[0,1].flatten().nonzero().flatten()[0]
        x[:,0].flatten(1)[:,first] = torch.arange(len(x))
        for arm in ('Ridge','POD','GP','KRR'):
            with self.subTest(arm=arm):
                with patch.object(c,'_families',wraps=c._families) as calls:
                    model = c.fit(arm,x,y)
                self.assertEqual(len(calls.call_args_list),4)
                self.assertEqual(model.choice['folds'],3)
                self.assertIn(model.choice['penalty'],c.PENALTIES)
                self.assertGreaterEqual(model.choice['oof_rmse'],0.)
                all_ids = set(range(len(x)))
                held = []
                for call in calls.call_args_list[:3]:
                    ids = call.args[1][:,0].long()
                    self.assertEqual(len(ids),18)
                    torch.testing.assert_close(call.args[2],y[ids].double())
                    held.extend(all_ids-set(ids.tolist()))
                self.assertEqual(sorted(held),sorted(all_ids))
                self.assertEqual(len(calls.call_args_list[-1].args[1]),len(x))

    def test_sparse_gp_stationarity_and_joint_covariance(self):
        x,y = _data(32,sparse=True)
        ids,center = c._layout(x)
        z = c._observed(x,ids)
        cov,cross = c._gp(z-z.mean(0),y.double()-y.double().mean(0),ids,center)
        self.assertEqual(cross.shape,(75,100))
        self.assertGreater(cross.abs().sum(),0)
        torch.testing.assert_close(cov,cov.T)
        torch.testing.assert_close(cov.diag(),cov[0,0].expand(len(ids)))
        self.assertGreaterEqual(torch.linalg.eigvalsh(cov).min(),-1.e-8)

    def test_reject_target_mask_and_layout_change(self):
        x,y = _data()
        bad = x.clone()
        bad[:,1,10,10] = 1.
        for arm in c.ARMS:
            with self.assertRaises(ValueError):
                c.fit(arm,bad,y)
            with self.assertRaises(ValueError):
                c.fit(arm,x.double(),y)
            with self.assertRaises(ValueError):
                c.fit(arm,x,y[:,:99])
        with self.assertRaises(ValueError):
            c.fit('unknown',x,y)
        model = c.fit('Ridge',x,y)
        bad = x.clone()
        bad[0,2,1,1] = .1
        with self.assertRaises(ValueError):
            model.predict(bad)
        with self.assertRaises(ValueError):
            c.fit('Mean',bad,y)


if __name__=='__main__':
    unittest.main()
