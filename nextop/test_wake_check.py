import copy
import unittest
from unittest.mock import patch
import torch

from . import wake_check as w
from .test_flow import _air, _cylinder


class WakeTest(unittest.TestCase):
    def test_anchor_and_gate(self):
        for a,b in (_air(),_cylinder()):
            model = w.Tether(a, True)
            query = w.r.visible(b)
            f = model.encode(query)
            self.assertTrue(torch.isfinite(f['mean']).all())
            baseline = model.base.encode(query)
            self.assertTrue(torch.equal(model.base(baseline)['mean'],f['mean']))
            self.assertTrue((f['amp'].abs()<=baseline['scale'].abs()+1.e-6).all())
            pred = model(f)['mean']
            self.assertTrue(((pred-f['mean']).abs() <= f['amp'].abs()+1.e-5).all())
            model.gated = False
            self.assertTrue(torch.equal(baseline['scale'], model.encode(query)['amp']))

    def test_fits(self):
        a,b = _cylinder()
        with patch.object(w,'STEPS',2):
            for arm in ('Tether','Clip','Flow','FlowRidge'):
                obj,_,steps = w.fit(a,arm,1)
                self.assertEqual(steps,0 if arm=='FlowRidge' else 2)
                y = w.r.predict(obj,w.r.visible(b))
                self.assertTrue(torch.isfinite(y).all())
                fresh = copy.deepcopy(obj)
                fresh.load_state_dict(obj.state_dict())
                torch.testing.assert_close(w.r.predict(fresh,w.r.visible(b)),y)
