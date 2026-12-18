from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from . import adaptive, stress, tail
from .test_response import _draw


class ExtraChecks(unittest.TestCase):
    def test_prior_kernel(self):
        x,y = _draw("sparse",16,71)
        q,_ = _draw("sparse",4,72)
        m = adaptive.fit(x,y)
        z = m.predict(q)
        self.assertTrue(z.isfinite().all())
        self.assertEqual(z.shape,(4,100))
        q[:,0,5:15,5:15] = torch.nan
        torch.testing.assert_close(m.predict(q),z)
        q[0,1,9,9] = 1.
        with self.assertRaises(ValueError):
            m.predict(q)

    def test_queue(self):
        jobs = list(tail.jobs())
        self.assertEqual(len(set(jobs)),80)
        with TemporaryDirectory() as tmp:
            d = Path(tmp)
            with tail.claim(d,"a",1) as a, tail.claim(d,"a",2) as b:
                self.assertTrue(a)
                self.assertFalse(b)
            self.assertEqual((d/"a.done").read_text().strip(),"1")

    def test_strongest_reselected(self):
        arms = ("Resolve","Adaptive","Uniform")
        rec = {("CFD",a,s):dict(errors=[v]*12) for s in (0,1)
               for a,v in zip(arms,(1.,1.4-s*.5,1.7))}
        row = stress.challenge(rec,["CFD"],arms,(0,1),arms[1:],"abs","all",400)[0]
        self.assertAlmostEqual(row["ratio"],1/1.15)
        self.assertEqual(row["seed_wins"],1)
        self.assertFalse(row["stable"])
        self.assertTrue(row["crossed_hi95"]>1.)
