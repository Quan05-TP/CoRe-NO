"""Single-thread CPU audit of generation, isolation and physical checks."""
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
import torch

from .generate import cases, forcing, integrate, locations, run, sensor_indices
from .score import diagnostic


class Conjugate(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_control_design(self):
        main=list(cases(False))
        self.assertEqual(len(main),256)
        self.assertEqual(len({s for _,s in main}),256)
        self.assertFalse(set(s for _,s in cases(True)) & {s for _,s in main})
        self.assertEqual(len(set(sensor_indices())),64)
        self.assertTrue(np.all(abs(locations(32)[sensor_indices(),1]-.5)>.125))
        for family,s in main:
            ood="ood" in family
            _,_,p=forcing(s,ood)
            peaks=p.argmax(-1)
            self.assertTrue(np.all((peaks%2)==int(ood)))
            self.assertTrue(np.all(peaks[0]!=peaks[1]))

    def test_refinement(self):
        pair,stats=integrate("test-id-000",722000,64,.02,"cpu",False)
        self.assertLess(stats["heat_error"],1.e-10)
        fine=pair["y2"].reshape(2,32,2,64,2).mean((2,4))
        np.testing.assert_allclose(fine,pair["y"].reshape(2,32,64),atol=1.e-12)

    def test_smoke(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            run(root,"cpu",True)
            run(root,"cpu",True)
            folder=root/"CH"
            metadata=json.loads((folder/"provenance.json").read_text("utf8"))
            self.assertLess(metadata["max_heat_residual"],1.e-10)
            self.assertTrue(metadata["smoke"])
            for split in ["train","val"]:
                with np.load(folder/(split+".npz")) as f:
                    self.assertEqual(set(f.files),{"x","q","y","group"})
                    self.assertEqual(f["y"].shape[1:],(64,1))
                    self.assertEqual(f["x"].shape[1:],(128,10))
            for view in ["test","test_pre"]:
                with np.load(folder/(view+".npz")) as f:
                    y=f["y"]
                result=diagnostic(folder,view,y)
                self.assertEqual(result["paired_response_error_rms"],0)
                self.assertLess(result["predicted_slab_heat_rms"],1.e-8)
                self.assertGreater(result["paired_field_signal_rms"],1.e-6)
                with self.assertRaises(ValueError):
                    diagnostic(folder,view,y[:-1])
            # No wrong-mode publication or silent rerun over a corrupt cache.
            with self.assertRaises(ValueError):
                run(root,"cpu",False)
            with (folder/"val.npz").open("ab") as f:
                f.write(b"x")
            with self.assertRaises(ValueError):
                run(root,"cpu",True)


if __name__=="__main__":
    unittest.main()
