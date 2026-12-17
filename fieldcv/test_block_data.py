"""Geometry and parity checks using synthetic layouts only."""
import json
from unittest import TestCase, main
from unittest.mock import patch

import numpy as np

from .block_data import load_block
from .test_spatial_data import fixture


def call(raw, task, seed, design, width):
    with patch("fieldcv.block_data.load", return_value=raw):
        return load_block(task, None, None, seed, 4, design, width)


class BlockDataTest(TestCase):
    def test_paired_geometry_and_counts(self):
        for task in ("HX", "LDC", "Lake", "AR", "PO"):
            for width in (.25, .5):
                for seed in (41, 57, 89):
                    with self.subTest(task=task, width=width, seed=seed):
                        raw = fixture(task == "Lake")
                        if task in ("AR", "PO"):
                            raw[0]["q"][:, :, 0] += np.arange(4)[:, None] * .001
                        a = call(raw, task, seed, "fixed", width)
                        b = call(raw, task, seed, "complement", width)
                        for k in a[1]:
                            np.testing.assert_array_equal(a[1][k], b[1][k])
                        for j in (2, 3, 4):
                            np.testing.assert_array_equal(a[j], b[j])
                        np.testing.assert_array_equal(a[0]["x"], b[0]["x"])
                        self.assertEqual(a[5]["sites_per_reference"], b[5]["sites_per_reference"])
                        self.assertEqual(a[5]["support_points"], b[5]["support_points"])
                        for s,z,y,sd,g,m in (a,b):
                            json.dumps(m, allow_nan=False)
                            self.assertNotIn("y", z)
                            self.assertGreater(m["gap_min"], 1.e-6)
                            axis = m["geometry"]["axis"]
                            left = m["geometry"]["lower"]
                            right = m["geometry"]["upper_bound"]
                            self.assertEqual(right-left, .5 if task=="Lake" else width)
                            def held(q):
                                return (left <= q) & (q < right)
                            self.assertFalse(held(s["q"][s["w"]>0,axis]).any())
                            self.assertTrue(held(z["q"][z["w"]>0,axis]).all())
                            available = (~held(raw[0]["q"][...,axis])).sum(1)
                            np.testing.assert_array_equal((available+1)//2, m["sites_per_reference"])
                            np.testing.assert_allclose(s["w"].sum(1), 1.)
                            np.testing.assert_allclose(z["w"].sum(1), 1.)
                            np.testing.assert_array_equal(g,z["x"][:,0,0])
                        if task in ("HX","LDC"):
                            self.assertTrue((a[0]["q"]==a[0]["q"][0]).all())
                            self.assertEqual(b[5]["eligible_unique"],b[5]["support_unique"])
                            self.assertGreater(b[5]["support_unique"],a[5]["support_unique"])

    def test_lake_single_point_and_empty_object(self):
        raw = fixture(True)
        raw[0]["w"][0,1:] = 0.
        raw[0]["w"][2,:12] = 0.
        for design in ("fixed","complement"):
            s,z,_,_,_,m = call(raw,"Lake",611,design,.25)
            self.assertEqual(m["single_option"],1)
            self.assertEqual(m["dropped_references"],1)
            self.assertEqual(m["width"],.5)
            self.assertEqual(m["sites_per_reference"][0],1)
            self.assertFalse(s["y"][s["w"]==0].any())
            self.assertFalse(s["q"][s["w"]==0].any())
            np.testing.assert_array_equal(s["x"][:,0,0],[0,1,3])

    def test_no_label_selection(self):
        raw = fixture()
        a = call(raw, "HX", 912, "complement", .5)
        raw[0]["y"][:]=np.random.default_rng(98).normal(size=raw[0]["y"].shape)
        raw[2][:]=37.
        b = call(raw, "HX", 912, "complement", .5)
        self.assertEqual(a[-1], b[-1])
        for i in (0,1):
            np.testing.assert_array_equal(a[i]["q"],b[i]["q"])
            np.testing.assert_array_equal(a[i]["w"],b[i]["w"])

    def test_reject_unpaired_design(self):
        raw = fixture()
        for name, width in [("bad", .5), ("fixed", .2)]:
            with self.assertRaises(ValueError):
                call(raw, "HX", 9, name, width)
        raw[0]["q"][0,0,0] += .1
        with self.assertRaises(ValueError):
            call(raw, "HX", 9, "fixed", .5)


if __name__ == "__main__":
    main()
