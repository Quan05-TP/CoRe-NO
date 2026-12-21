"""CPU-only source invariance checks. No H10 query or test targets."""
import unittest
import numpy as np
import torch

from . import synthetic_fit as run


class SyntheticFitTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Tiny source controls independent of the default H10 layout files.
        cls.sites = np.array([
            [0,0],[0,9],[3,12],[4,9],[6,15],[7,19],[9,4],[10,15],
            [11,0],[12,19],[13,4],[15,9],[15,14],[19,7],[19,12]])
        cls.x,cls.y = run.source(cls.sites,"mixed","train")
        cls.v,cls.w = run.source(cls.sites,"mixed","validation")
        cls.xf,xfp,mu,sd = run.normalized(cls.sites,cls.x)
        cls.xfp = xfp
        cls.yf = ((cls.y-mu)/sd).astype("f4")
        cls.vf,_,mu,sd = run.normalized(cls.sites,cls.v)
        cls.wf = ((cls.w-mu)/sd).astype("f4")

    def test_mixed_exact_pencil(self):
        predict,meta = run.analytic_fit(self.x,self.y,"PencilModal")
        self.assertEqual(meta["rank"],10)
        self.assertEqual(meta["nullity"],10)
        np.testing.assert_allclose(predict(self.v),self.w,atol=1e-10,rtol=1e-10)

    def test_builtin_basis_positive(self):
        pred = run.frozen_basis(self.sites,self.vf.numpy())
        self.assertLess(np.linalg.norm(pred-self.wf)/np.linalg.norm(self.wf),1e-5)

    def test_frozen_diagnostics(self):
        xy = torch.tensor(self.sites,dtype=torch.long)
        net = run.make("full",123)
        with torch.inference_mode():
            raw,d = run.diagnostic(net,xy,self.xf[:36],self.xfp[:36])
            expected = net.diagnostics(self.xf[:36],xy,self.xfp[:36])["modal"].numpy()
            np.testing.assert_allclose(raw,expected,atol=1e-5)
        self.assertGreater(d["weight_entropy"],0)
        self.assertLess(d["gate_change"],1)

    def test_matched_normalized_information(self):
        predict,meta = run.analytic_fit(self.xf.numpy(),self.yf,"PencilModal")
        # Shared recentering adds the time-constant outside direction.
        self.assertEqual(meta["rank"],11)
        self.assertEqual(meta["nullity"],11)
        y = predict(self.vf.numpy())
        self.assertLess(np.linalg.norm(y-self.wf)/np.linalg.norm(self.wf),1e-5)
        np.testing.assert_allclose(y[:1],predict(self.vf[:1].numpy()),atol=1e-8)
        with self.assertRaises(ValueError):
            run.analytic_fit(self.xf.numpy(),np.tile(self.yf,(1,3,1)),"PencilModal")

    def test_single_law_dmd(self):
        x,y = run.source(self.sites,"fixed","train")
        predict,meta = run.analytic_fit(x,y,"DMDModal")
        self.assertEqual(meta["rank"],10)
        np.testing.assert_allclose(predict(self.v),self.w,atol=1e-10,rtol=1e-10)

    def test_new_sensing_full_column_rank(self):
        for family in run.BASIS:
            a = self.sites@run.frequencies(family).T
            h = np.column_stack([np.ones(len(a)),np.cos(a),np.sin(a)])
            self.assertEqual(np.linalg.matrix_rank(h),11)

    def test_oracle_recovers_known_basis(self):
        for family in run.BASIS:
            for mech in run.KINDS:
                x,y = run.sample(self.sites,mech,family,0.,10021,16)
                forecast = run.known_basis(self.sites,family,x)
                np.testing.assert_allclose(forecast,y,atol=1e-9,rtol=0.)

    def test_nonmodal_source_rejected(self):
        rng = np.random.default_rng(192)
        x = rng.normal(size=(192,5,15))
        with self.assertRaises(ValueError):
            run.solve_encoder(x,"PencilModal")

    def test_cpu_and_prior_invariance(self):
        xy = torch.tensor(self.sites,dtype=torch.long)
        x,p = self.xf[:5],self.xfp[:5]
        for kind in run.NAMES:
            net = run.make(kind,34)
            y = run.evaluate_tensor(net,xy,x,p)
            self.assertEqual(y.device.type,"cpu")
            self.assertEqual(tuple(y.shape),(5,2,100))
            self.assertTrue(torch.isfinite(y).all())
            if kind=="direct":
                torch.testing.assert_close(y,run.evaluate_tensor(net,xy,x,3*p-100))
            run.loss.objective(y,torch.from_numpy(self.yf[:5])).backward()
            for wd in net.parameters():
                if wd.grad is not None:
                    self.assertTrue(torch.isfinite(wd.grad).all())

    def test_zero_and_shape(self):
        q = run.error_arrays(np.zeros_like(self.w),self.w)
        self.assertAlmostEqual(run.metrics(q)["pooled_skill_pct"],0.)
        self.assertAlmostEqual(run.metrics(q)["cosine"],0.)
        check = run.metrics(run.error_arrays(self.w,self.w))
        self.assertEqual(check["center_rmse"],0.)
        self.assertEqual(check["pooled_skill_pct"],100.)
        self.assertAlmostEqual(check["cosine"],1.)

    def test_shifted_observations_not_targets(self):
        for basis in run.BASIS:
            clean,t = run.sample(self.sites,"wave",basis,0.,917,31)
            noisy,ref = run.sample(self.sites,"wave",basis,.05,917,31)
            np.testing.assert_array_equal(t,ref)
            self.assertGreater(np.linalg.norm(clean-noisy),1.)

    def test_shift_recovery_readout(self):
        op = run.make("full",23)
        xy = torch.tensor(self.sites,dtype=torch.long)
        delta = .09*np.sign(run.OFFSET)
        k = run.MODES+delta
        x = self.xf[:11]
        with torch.inference_mode():
            op.adapt[-1].weight.zero_()
            op.adapt[-1].bias.zero_()
            before = run.first_dictionary_shift(op,x,xy,k)
            self.assertAlmostEqual(before,float(np.sqrt((delta**2).mean())),places=6)
            op.shift[0].copy_(torch.tensor(np.arctanh(delta/.13)))
            self.assertLess(run.first_dictionary_shift(op,x,xy,k),1e-6)
            actual = op._basis(x-x.mean((1,2),keepdim=True),xy)[0][0,0].numpy()
            phase = (self.sites-9.5)@k.T
            np.testing.assert_allclose(actual[:,::2],np.cos(phase),atol=1e-6)
            np.testing.assert_allclose(actual[:,1::2],np.sin(phase),atol=1e-6)

    def test_mismatched_target_breaks_theorem(self):
        predict,_ = run.analytic_fit(self.x,self.y,"PencilModal")
        q,y = run.sample(self.sites,"wave","new",0.,715,29)
        self.assertGreater(np.linalg.norm(predict(q)-y),1.)
        np.testing.assert_allclose(run.known_basis(self.sites,"new",q),y,atol=1e-9)


if __name__=="__main__":
    unittest.main()
