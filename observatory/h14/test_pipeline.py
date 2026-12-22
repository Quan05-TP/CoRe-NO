"""H14 split, control and deployment invariants on synthetic CPU inputs only."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from observatory.inputs import save, sha
from observatory.h13 import calibration, trace as old_trace
from . import decision, infer, laws, menu, model, policy, prepare, trace, train


class Pipeline(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(185)
        torch.manual_seed(185)

    def test_budget_and_time_offsets(self):
        self.assertEqual(len(np.unique(menu.PLANS, axis=0)), 54)
        np.testing.assert_array_equal(menu.PLANS[:48], menu.old.PLANS)
        x = self.rng.normal(size=(54, 13, 3, 20, 20))
        z = menu.select(x, menu.PLANS)
        for i, plan in enumerate(menu.PLANS):
            self.assertEqual(len(np.unique(plan, axis=0)), 75)
            np.testing.assert_array_equal(plan[:50], menu.FIRST)
            self.assertFalse(np.all((plan[:, 2:] >= 5) & (plan[:, 2:] < 15), axis=1).any())
            if i >= 48:
                np.testing.assert_array_equal(8-plan[50:, 0], np.repeat([40,32,24,16,8], 5))
                np.testing.assert_array_equal(plan[:, 1], 0)
                for j, step in enumerate([0,1,2,3,4]):
                    row, col = menu.EXTRA[i-48].T
                    np.testing.assert_array_equal(z[i, 50+5*j:55+5*j], x[i, step, 0, row, col])
        n, s = menu.normalize(z, np.arange(len(z)))
        b = x*np.array([4,2,6])[None,None,:,None,None]+3
        u, v = menu.normalize(menu.select(b, menu.PLANS), np.arange(len(z)))
        np.testing.assert_allclose(n, u, atol=1.e-8)
        np.testing.assert_allclose(s*4, v)
        for bad in ([-32,1,0,0], [9,0,0,0], [4,0,5,5]):
            with self.assertRaises(ValueError):
                menu.select(x, np.array([bad]))

    def test_observations_and_restrictions(self):
        x = self.rng.normal(size=(7,13,3,20,20))
        p = policy.Policy(self.rng.normal(size=(16,50)), self.rng.normal(size=(16,16)),
                          self.rng.normal(size=(16,54,16)), self.rng.normal(size=(16,16)))
        def choose(a):
            return p.choose(a, laws.pilot_features(a)[1], np.zeros(len(a), int))[0]
        first = menu.select(x, menu.FIRST)
        chosen = choose(first)
        for j, name in enumerate(menu.POLICIES):
            ids = chosen[j]
            z = np.full_like(x, np.nan)
            for i, k in enumerate(ids):
                idx = menu.PLANS[k].copy()
                idx[:, 0] = np.searchsorted(menu.TIMES, idx[:, 0])
                z[i][tuple(idx.T)] = x[i][tuple(idx.T)]
            read, actual = menu.acquire(z, lambda a: choose(a)[j])
            np.testing.assert_array_equal(actual, ids)
            np.testing.assert_array_equal(read, menu.select(x, menu.PLANS[ids]))
            site, span, channel = np.array(menu.ACTIONS)[ids].T
            if name == "Short":
                self.assertTrue((span == 0).all())
            if name == "Recent":
                self.assertTrue((span < 2).all())
            if name == "Scalar":
                self.assertTrue((channel == 0).all())
            if name == "NoSpace":
                self.assertTrue((site == 0).all())
            if name == "Farthest":
                self.assertTrue((ids == 0).all())
        # Seeded random acquisition uses a separate draw at each row index.
        selected = [j for j, name in enumerate(menu.POLICIES) if name != "Random"]
        for i in range(len(first)):
            np.testing.assert_array_equal(chosen[selected, i], choose(first[i:i+1])[selected, 0])

    def test_source_and_archive_boundary(self):
        self.assertEqual(prepare.TRAINING, {"Acoustic": ("RB",), "RB": ("Acoustic",)})
        with TemporaryDirectory() as folder:
            root = Path(folder)
            f = root/"data"/"RB.test.npz"
            n = prepare.TEST["RB"]
            x = np.zeros((n,13,3,20,20), np.float32)
            def check(**kw):
                save(f, x=x, group=np.arange(n), block=np.zeros(n), **kw)
                (root/"inventory.json").write_text(json.dumps({f.name:sha(f)}))
                return prepare.load(root, "RB", "test")
            self.assertEqual(set(check()), {"group","block","x"})
            with self.assertRaisesRegex(ValueError, "contents"):
                check(y=np.ones((n,2,100)))
            x[:,0,1,0,0] = 1.
            with self.assertRaisesRegex(ValueError, "early"):
                check()
            x[:,0] = 0.
            x[:,-1,0,9,9] = 1.
            with self.assertRaisesRegex(ValueError, "interior"):
                check()
            (root/"labels").mkdir()
            for fn, args in [(prepare.make, ("RB",)), (decision.run, ("RB",)),
                             (prepare.build, ("RB", None, "steps"))]:
                with self.assertRaisesRegex(ValueError, "closed"):
                    fn(root, *args)

    def test_train_validation_reward_split(self):
        k, n, v, h = 54, 32, 16, 16
        ids = np.arange(n+v+h)
        def marked(dims):
            return np.broadcast_to(ids.reshape(1,-1,*([1]*len(dims))), (k,len(ids),*dims)).astype("f4")
        c = dict(cut=n, z=marked((75,)), feat=marked((16,40)), y=marked((16,)),
                 first=self.rng.normal(size=(len(ids),50)), sd=np.ones((k,len(ids),1)))
        as_tensor = torch.as_tensor
        with patch.object(torch, "as_tensor", side_effect=lambda a, device: as_tensor(a)):
            a,b = train.data(c)
        for batch, chosen in ((a,ids[:n]), (b,ids[n:n+v])):
            np.testing.assert_array_equal(batch[1], np.repeat(np.arange(k),len(chosen)))
            for z in (batch[0],batch[2],batch[3]):
                np.testing.assert_array_equal(z.flatten(1)[:,0], np.tile(chosen,k))
        # Only the independent source reward tail may reach policy design.
        def response(net, inputs):
            z, plans, feat = inputs
            expected = np.tile(ids[-h:], k)
            np.testing.assert_array_equal(z[:,0], expected)
            np.testing.assert_array_equal(feat[:,0,0], expected)
            np.testing.assert_array_equal(plans, np.repeat(np.arange(k), h))
            # Exactly action 51 recovers every calibration label.
            return z[:,:16]*(plans[:,None] == 51), None
        state = model.Reader("Transfer").state_dict()
        with patch.object(prepare,"read",return_value=c), patch.object(train,"receipt"), \
                patch.object(torch,"load",return_value={"steps":state}), \
                patch.object(decision,"gate",side_effect=response) as gate:
            p = decision.design(Path("dummy"), "RB", "steps")
        self.assertEqual(gate.call_count, 8)
        self.assertEqual(p.fixed, 51)
        self.assertEqual(p.delta.shape, (h,k))
        np.testing.assert_array_equal(p.delta.argmax(1), 51)
        np.testing.assert_allclose(p.x, policy.signature(c["first"][-h:]))

    def test_extended_and_legacy_controls(self):
        a = self.rng.normal(size=(4,75))
        for k in (0,19,32,44):
            np.testing.assert_allclose(trace.predict(a,k), old_trace.predict(a,k), atol=1.e-9)
        for k in (48,53):
            idx, obs = trace._sites(k)
            self.assertEqual(len(idx), 75)
            np.testing.assert_array_equal(np.asarray(obs)[:25,2], np.repeat([-40,-32,-24,-16,-8],5))
            self.assertTrue(np.isfinite(trace.predict(a,k)).all())
            self.assertTrue(np.isfinite(prepare.gp(a,k)).all())
        # GP and scalar Trace must not mistake a velocity for a scalar.
        b = a.copy()
        b[:,50:] += 10.
        for fn in (trace.predict, prepare.gp):
            np.testing.assert_allclose(fn(a,43), fn(b,43), atol=1.e-9)
        f = prepare.features(a,53)
        pred = self.rng.normal(size=(21,16))
        feat = np.tile(f,(6,1,1))[:21]
        y = self.rng.normal(size=(16,16))
        def cal(n):
            return calibration.calibrate(pred[:n],feat[:n],np.ones((n,1)),y)[0]
        np.testing.assert_allclose(cal(17), cal(21)[:1])

    def test_models_and_gate(self):
        z, f, y = torch.randn(6,75), torch.randn(6,16,40), torch.randn(6,16)
        ids = torch.tensor([50,53,32,0,17,4])
        for arm in model.ARMS:
            m = model.Reader(arm)
            loss = m.loss(z,ids,f,y)
            loss.backward()
            self.assertTrue(torch.isfinite(loss))
            self.assertTrue(all(g.grad is not None and torch.isfinite(g.grad).all()
                                for g in m.parameters() if g.requires_grad))
            with torch.no_grad():
                m.eval()
                torch.testing.assert_close(m(z,ids,f)[:1], m(z[:1],ids[:1],f[:1]),
                                           atol=1.e-5, rtol=1.e-4)
                if "Gate" in infer.variants(arm):
                    a, logit = m.transfer(z,ids,f)
                    p, prob = decision.gate(m,(z,ids,f))
                    torch.testing.assert_close(prob, logit.sigmoid())
                    torch.testing.assert_close(p,(a*(prob>.5))@m.rot.T)
                    reverse = f.clone()
                    reverse[:,:,:7].neg_()
                    reverse[:,:,14:20].neg_()
                    q, prob2 = decision.gate(m,(-z,ids,reverse))
                    torch.testing.assert_close(q,-p)
                    torch.testing.assert_close(prob2,prob)
        for slot in range(8):
            jobs = list(train.jobs(slot))
            self.assertCountEqual(jobs, [(t,a) for t in prepare.TASKS for a in model.ARMS])

    def test_inference_unpack(self):
        # Real inference control flow, replacing CUDA placement and training
        # artifacts only. Error if one policy's calibration or predictions
        # get assigned to a different policy or budget.
        task = "RB"
        n, h, j = prepare.TEST[task], prepare.N["cal"], len(menu.POLICIES)
        total = (n+h)*j
        arm = "Transfer"
        net = model.Reader(arm).eval()
        state = {b:net.state_dict() for b in decision.BUDGETS}
        tensor = torch.tensor
        with TemporaryDirectory() as d:
            root = Path(d)
            expected = {}
            for b in decision.BUDGETS:
                z = torch.randn(total,75)
                ids = torch.arange(total) % len(menu.PLANS)
                feat = torch.randn(total,16,40)
                sd = self.rng.uniform(.01,2.,size=(total,1))
                save(infer.query(root,task,b),z=z.numpy(),ids=ids.numpy(),
                     feat=feat.numpy(),sd=sd,cal_n=h,cal_y=np.zeros((h,16)))
                with torch.no_grad():
                    take = np.arange(total).reshape(j,h+n)[:,h:]
                    expected[b] = (decision.gate(net,(z,ids,feat))[0].numpy()*sd)[take]
            record = dict(sha="mock", steps_step=32, clock_step=256)
            with patch.object(train,"receipt",return_value=record), \
                    patch.object(torch,"load",return_value=state), \
                    patch.object(torch.cuda,"synchronize"), \
                    patch.object(model,"ARMS",(arm,)), \
                    patch.object(model.Reader,"cuda",lambda m: m), \
                    patch.object(torch,"tensor",side_effect=lambda x,**kw: tensor(
                        x,**{k:v for k,v in kw.items() if k!="device"})):
                infer.infer(root,task,0)
            preds = prepare.read(root/"pred"/"RB.0.npz")
            for b in decision.BUDGETS:
                np.testing.assert_allclose(preds[b+".Transfer.Gate"],expected[b])


if __name__ == "__main__":
    unittest.main()
