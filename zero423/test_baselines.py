"""Offline CPU gradient and protocol tests for every compact model."""
import os
for name in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[name] = "1"
import unittest
import torch
if __package__:
    from .baselines import BASELINES, build_baseline
else:
    from baselines import BASELINES, build_baseline


class Operators(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        torch.manual_seed(11)
        self.x = torch.rand(2,17,9)
        self.x[...,2] = (self.x[...,2]>.5).float()
        self.q = torch.rand(2,13,2)
        self.y = torch.randn(2,13,3)
        self.ctx = dict(x=torch.rand(2,3,17,9),q=torch.rand(2,3,7,2),
                        y=torch.randn(2,3,7,3))

    def test_each(self):
        self.assertEqual(len(BASELINES),17)
        for code in BASELINES:
            with self.subTest(model=code):
                m = build_baseline(code,9,3,width=12)
                opt = torch.optim.Adam(m.parameters(),lr=1e-3)
                args = self.x,self.q,self.ctx
                if hasattr(m,'loss'):
                    loss = m.loss(*args,self.y)
                else:
                    loss = (m(*args)-self.y).square().mean()
                self.assertTrue(torch.isfinite(loss))
                loss.backward()
                grads = [p.grad for p in m.parameters() if p.grad is not None]
                self.assertTrue(grads and all(torch.isfinite(p).all() for p in grads))
                self.assertTrue(any(p.abs().sum()>0 for p in grads))
                opt.step()
                m.eval()
                with torch.no_grad():
                    y = m(*args)
                    self.assertEqual(y.shape,self.y.shape)
                    self.assertTrue(torch.isfinite(y).all())
                    chunk = torch.cat([m(self.x,c,self.ctx) for c in self.q.split(6,1)],1)
                    torch.testing.assert_close(chunk,y,atol=2e-5,rtol=2e-5)
                    self.assertTrue(torch.isfinite(m(self.x,self.q)).all())
                    if code in {"ICON","B","DK","NP"}:
                        perm = {k:v.flip(1) for k,v in self.ctx.items()}
                        torch.testing.assert_close(m(self.x,self.q,perm),y,atol=2e-5,rtol=2e-5)
                        changed = dict(self.ctx,y=self.ctx["y"]+2)
                        self.assertFalse(torch.allclose(y,m(self.x,self.q,changed)))

    def test_scalar(self):
        for code in BASELINES:
            with self.subTest(model=code),torch.no_grad():
                m = build_baseline(code,3,1,width=8)
                pred = m(torch.ones(1,1,3),torch.tensor([[[0.,0.],[1.,1.]]]))
                self.assertEqual(pred.shape,(1,2,1))
                self.assertTrue(torch.isfinite(pred).all())

    def test_no_implicit_aliases(self):
        self.assertEqual(len(set(BASELINES.values())),len(BASELINES))
        with self.assertRaises(ValueError):
            build_baseline("unknown",9,2)

    def test_autocast(self):
        for code in BASELINES:
            with self.subTest(model=code):
                model = build_baseline(code,9,3,width=16)
                args = self.x,self.q,self.ctx
                with torch.autocast("cpu",dtype=torch.bfloat16):
                    loss = model.loss(*args,self.y) if hasattr(model,"loss") else (
                        model(*args)-self.y).square().mean()
                loss.backward()
                self.assertTrue(torch.isfinite(loss))
                for p in model.parameters():
                    if p.grad is not None:
                        self.assertTrue(torch.isfinite(p.grad).all())


if __name__ == "__main__":
    unittest.main()
