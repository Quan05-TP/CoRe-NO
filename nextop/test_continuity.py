from unittest import TestCase

import numpy as np
import torch
from . import continuity as c, runner
from .test_mesh import _toy, _batches
from .test_variational import manufactured


class ContinuationTest(TestCase):
    def test_shift_and_replay(self):
        for shape in ('gap','smooth'):
            a,b,_=_batches(*_toy(shape))
            for arm in runner.TRACES:
                fit=runner.Fit(a,arm)
                x=runner.predict(fit,b,batch=4)
                self.assertTrue(torch.isfinite(x).all())
                clone=runner.Fit(a,arm)
                clone.load_state_dict(fit.state_dict())
                torch.testing.assert_close(x,runner.predict(clone,b,batch=1))
                with self.assertRaises(ValueError):
                    fit.encode(a)

    def test_curl_reflection(self):
        rng=np.random.default_rng(43)
        a=rng.uniform(-.9,.9,(10,2))
        b=rng.uniform(-.5,.5,(15,2))
        x=c.curl(a,b,.31)
        y=c.curl(a,b*[1.,-1.],.31)
        np.testing.assert_allclose(x[:15],y[:15],atol=1.e-9)
        np.testing.assert_allclose(x[15:],-y[15:],atol=1.e-9)

    def test_weak_modes(self):
        a=manufactured(1)
        b=runner.visible(manufactured(1,seed=4))
        fit=runner.Fit(a,'WeakModes')
        y=runner.predict(fit,b)
        self.assertTrue(torch.isfinite(y).all())
        clone=runner.Fit(a,'WeakModes')
        clone.load_state_dict(fit.state_dict())
        torch.testing.assert_close(y,runner.predict(clone,b,batch=2))
