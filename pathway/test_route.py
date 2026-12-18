"""Tests independent of the H8 labels and checkpoints."""
import unittest
import numpy as np
import torch
from candidate import physics
from evolve import panel
from subspace import physical
from . import bridge,model,hybrid,cone,infer,score,known


class RouteTests(unittest.TestCase):
    def test_same_target_and_causal_residual(self):
        v=physics._maps(tuple(np.argwhere(panel.MASK).ravel()))[0].reshape(72,75,2,100)
        pred,_,_,r,path,var=bridge.bank()
        np.testing.assert_allclose(pred[:,:,:100],v.mean(2),atol=1.e-8)
        np.testing.assert_allclose(pred[:,:,100:],v[:,:,1]-v[:,:,0],atol=1.e-8)
        np.testing.assert_allclose(r.sum(1),0.,atol=1.e-8)
        np.testing.assert_array_equal(r[:,60:,:15],0.)
        np.testing.assert_array_equal(r[:,60:,15:],np.tile(np.eye(15),(72,1,1)))
        np.testing.assert_allclose((pred-r@path)[:,45:],0.,atol=1.e-7)
        self.assertTrue(np.min(var)>0.)

    def test_matched_law(self):
        for k in list(bridge.inputs())[::10]:
            row=known.measure(k)
            for name,value in row.items():
                self.assertGreaterEqual(row["correct"]+1.e-10,value,name)

    def test_zero_gate_and_path_gradients(self):
        q=np.random.default_rng(171).standard_normal((3,5,20,20)).astype('f')
        q[:,:,~panel.MASK]=np.nan
        x=torch.from_numpy(q)
        for m,y in [(model,physical.predict(q)["SpectralProbe"]),(hybrid,cone.predict(q)["Cone"])]:
            f=m.build("Route",panel.MASK).eval()
            out=f(x)
            np.testing.assert_allclose(out.detach().numpy(),y,atol=2.e-6)
            out.square().mean().backward()
            g=f.net[-1].weight.grad
            self.assertTrue(torch.isfinite(g).all() and g.norm()>0.)
            with torch.no_grad():
                f.net[-1].bias.fill_(.6)
                signed=f(x)
                torch.testing.assert_close(signed[:1],f(x[:1]))
                f.arm="OffSite"
                self.assertGreater(float((signed-f(x)).norm()),1.e-6)
                f.arm="OffTime"
                self.assertGreater(float((signed-f(x)).norm()),1.e-6)

    def test_score_and_controls(self):
        self.assertEqual(len(set(infer.ALL)),147)
        self.assertEqual(len(set(infer.DEPLOYED)),135)
        for a in infer.PRIMARY:
            refs=score.controls(a)
            self.assertEqual(len(refs["full"]),134)
            self.assertTrue({a,*infer.EXTRA}.isdisjoint(refs["full"]))
            self.assertFalse(set(refs["matched"]).intersection(infer.HISTORY))
        self.assertEqual(infer.fold_for("Maze"),"Acoustic")
        y=np.ones((64,2,100))
        y[:,0]=0.
        pred=np.tile(y,(8,1,1,1))
        pred[:,:,1,score.DEPTH>=3]+=2.
        err,_=score.errors(pred,y)
        self.assertEqual((score.DEPTH>=3).sum(),16)
        np.testing.assert_allclose(err["change_center"],2.)
        np.testing.assert_allclose(err["change"],.8)
        np.testing.assert_allclose(err["change_edge"],0.)
