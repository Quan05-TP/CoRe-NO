"""CPU-only checks on synthetic probe fields. Run from the repository root."""
import io
import unittest
from types import SimpleNamespace

import numpy as np
import torch

from zero423.followup.spatial import Spatial, KERNELS, _solve, _kernel, _idw, _sq


def source(task='LDC'):
    rng = np.random.default_rng(125)
    n = 80
    d = 3 if task == 'LDC' else 4
    q = rng.uniform(0, 1, (80, 2)).astype('f')
    q = q[np.abs(q-.5).max(1)>.225][:40]
    z = rng.normal(size=(n, 3))
    x = np.zeros((n, 12, 3), 'f')
    x[..., 0] = np.linspace(0, 1, 12)
    x[..., 2] = z @ rng.normal(size=(3, 12))
    mean = np.column_stack([np.sin((j+1)*q[:, 0])+q[:, 1] for j in range(d)])
    delta = (1+q[:, :1])*np.arange(1,d+1)
    y = (mean + z[:, 0, None, None]*delta).astype('f')
    return SimpleNamespace(task=task, name='train', x=x, y=y, q=q, mask=None,
                           ym=y.mean((0,1)), ys=y.std((0,1)), observations=lambda ids:x[ids])


class TestSpatial(unittest.TestCase):
    def test_train_only(self):
        tr = source()
        tr.name = 'held_out'
        with self.assertRaises(ValueError):
            Spatial(tr)
        tr.name, tr.task = 'train', 'unsupported'
        with self.assertRaises(ValueError):
            Spatial(tr)

    def test_cardinality(self):
        a = source().q.astype('f8')
        d = _sq(a,a)
        for k in KERNELS:
            if k == 'idw':
                w = _idw(d)
            else:
                b, c = _solve(a,k)
                phi = np.column_stack((_kernel(d, k, np), np.ones(len(a)), a))
                w = phi @ b + _idw(d) @ c
            np.testing.assert_allclose(w,np.eye(len(a)),rtol=1e-7,atol=1e-7)

    def test_branch_and_gradient_match(self):
        for t in ('LDC','HX'):
            tr = source(t)
            x = torch.tensor(tr.x[:6])
            q = torch.tensor(tr.q).expand(6,-1,-1)
            y = torch.tensor((tr.y[:6]-tr.ym)/tr.ys)
            torch.manual_seed(4)
            simple = Spatial(tr,simple=True)
            torch.manual_seed(4)
            net = Spatial(tr)
            self.assertEqual((net.driver_rank, net.field_rank), (3,1))
            self.assertTrue(np.isfinite(net.cv_mse).all())
            torch.testing.assert_close(net(x,q), simple(x,q))
            self.assertLess(float((net(x,q)-y).abs().mean()), 2.e-4)
            for model in (net,simple):
                optimizer = torch.optim.AdamW(model.parameters(),lr=.001)
                loss = model.loss(x,q[:,1::2],None,y[:,1::2])
                loss.backward()
                self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters()))
                optimizer.step()
            for p,b in zip(net.parameters(),simple.parameters()):
                torch.testing.assert_close(p,b)

    def test_inference_queries(self):
        tr = source()
        x = torch.tensor(tr.x[:4])
        q = torch.rand(4,13,2)
        for simple in (False,True):
            net = Spatial(tr,32,simple=simple)
            out = net(x,q)
            self.assertEqual(out.shape,(4,13,3))
            self.assertTrue(torch.isfinite(out).all())
            torch.testing.assert_close(net(x,q,{'y':torch.full_like(out,float('nan'))}),out)
            torch.testing.assert_close(net(x,q.flip(1)),out.flip(1))
            torch.testing.assert_close(net(x,q[:,:6]),out[:,:6],atol=2.e-5,rtol=2.e-5)
            out.square().mean().backward()
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in net.parameters()))
            handle = io.BytesIO()
            torch.save(net.state_dict(),handle)
            handle.seek(0)
            other = Spatial(tr,32,simple=simple)
            other.load_state_dict(torch.load(handle,weights_only=True))
            torch.testing.assert_close(other(x,q),out)


if __name__ == '__main__':
    unittest.main()
