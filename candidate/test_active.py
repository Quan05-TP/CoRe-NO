"""Synthetic active-matter data integrity checks. No network access."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from . import active


class Active(unittest.TestCase):
    def test_time_and_core(self):
        self.assertEqual(active.START,20)
        z=np.zeros((7,256,256),dtype="<f4")
        z[:5,64:192,64:192]=6.
        z[5,64:192,64:192]=1.
        z[6,64:192,64:192]=2.
        x,y=active.project(z.tobytes())
        self.assertEqual(x.shape,(5,20,20))
        self.assertEqual(y.shape,(2,100))
        self.assertFalse(x.any())
        np.testing.assert_array_equal(y[0],np.ones(100))
        np.testing.assert_array_equal(y[1],2*np.ones(100))
        z[:5,:,:]=1.
        z[5:,:,:]=0.
        x,y=active.project(z.tobytes())
        self.assertFalse(x[:,5:15,5:15].any())
        np.testing.assert_array_equal(x[:,active.panel.MASK],np.ones((5,15)))
        self.assertFalse(y.any())

    def test_incomplete_and_invalid(self):
        with self.assertRaises(ValueError):
            active.project(b"x")
        z=np.zeros((7,256,256),dtype="<f4")
        z[2,0,0]=np.nan
        with self.assertRaises(ValueError):
            active.project(z.tobytes())
        with self.assertRaises(ValueError):
            active.inventory("validation")
        with self.assertRaises(ValueError):
            active.compile_panel(Path("x"),Path("x"))

    def test_full_export(self):
        def sample(i,cache,pilot=False):
            field=np.full((7,256,256),i,dtype="<f4")
            x,y=active.project(field.tobytes())
            n=2 if i<5 else 1
            key=f"group-{i}"
            rows=[(f"{key}-{j:03d}",key,x,y) for j in range(n)]
            return key,dict(trajectories={name:dict(sha256=name) for name,_,_,_ in rows}),rows
        with tempfile.TemporaryDirectory() as d:
            raw,public=Path(d)/"raw",Path(d)/"public"
            with patch.object(active,"inventory",return_value=range(21)),patch.object(active,"get",sample):
                active.compile_panel(raw,public)
            with np.load(public/active.NAME) as a,np.load(raw/active.NAME) as b:
                self.assertEqual(a.files,["readings"])
                self.assertEqual(a["readings"].shape,(26,5,15))
                self.assertEqual(b["y"].shape,(26,2,100))
                np.testing.assert_array_equal(a["readings"],b["x"][:,:,active.panel.MASK])
            with self.assertRaises(ValueError):
                active.write(raw/active.NAME,b"x")


if __name__=="__main__":
    unittest.main()
