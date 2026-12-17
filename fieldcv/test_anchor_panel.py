"""Run synthetic checks by default. Set FIELDCV_ROOT and FIELDCV_PO_ROOT
to include the local development split denominator audit.
"""
import json
import os
from pathlib import Path
from unittest import TestCase, main, skipUnless
from unittest.mock import patch

import numpy as np

from .anchor_panel import panel
from .block_data import load_block
from .test_spatial_data import fixture


class AnchorPanelTest(TestCase):
    def test_nearest_valid_boundary_and_alignment(self):
        raw = fixture(True)
        raw[4][:] = 5  # Repeated groups must not merge distinct profiles.
        raw[1]["w"][0, :12] = 0
        raw[1]["w"][1, 11] = 0
        raw[1]["w"][2, 12:] = 0
        args = ("Lake", None, None, 1103, 4, "fixed", .5)
        with patch("fieldcv.block_data.load", return_value=raw):
            old = load_block(*args)
            s, z, y, sd, g, m = panel(*args)
        for key in s:
            np.testing.assert_array_equal(s[key], old[0][key])
        for key in old[1]:
            np.testing.assert_array_equal(z[key], old[1][key][1:])
        self.assertNotIn("y", z)
        np.testing.assert_array_equal(y, old[2][1:])
        np.testing.assert_array_equal(sd, old[3])
        np.testing.assert_array_equal(g, [5, 5])
        for key, source in (("aq", raw[1]["q"]), ("ay", raw[2])):
            np.testing.assert_array_equal(z[key], source[[1, 3], [10, 11]][:, None])
        self.assertEqual((m["pre_anchor_objects"], m["dropped_no_anchor"],
                          m["validation_objects"], m["validation_groups"]), (3, 1, 2, 1))
        self.assertEqual(m["validation_points"], int((z["w"] > 0).sum()))
        json.dumps(m, allow_nan=False)

    def test_geometry_only_and_design_parity(self):
        raw = fixture()
        for width in (.25, .5):
            with patch("fieldcv.block_data.load", return_value=raw):
                a = panel("HX", None, None, 1117, 4, "fixed", width)
                raw[2][:] += 19.
                b = panel("HX", None, None, 1117, 4, "complement", width, k=2)
            np.testing.assert_array_equal(a[1]["aq"], b[1]["aq"][:, :1])
            np.testing.assert_allclose(a[1]["ay"] + 19., b[1]["ay"][:, :1])
            np.testing.assert_array_equal(a[1]["q"], b[1]["q"])
            geom = a[-1]["geometry"]
            pos = b[1]["aq"][..., geom["axis"]]
            self.assertTrue(((pos < geom["lower"]) | (pos >= geom["upper_bound"])).all())

    def test_none_when_unavailable_and_reject_bad_k(self):
        raw = fixture(True)
        args = ("Lake", None, None, 1103, 4, "fixed", .5)
        raw[1]["w"][:, :12] = 0
        with patch("fieldcv.block_data.load", return_value=raw):
            self.assertEqual(load_block(*args)[-1]["validation_objects"], 4)
            self.assertIsNone(panel(*args))
            for k in (0, -1, 1.5, True):
                with self.assertRaises(ValueError):
                    panel(*args, k=k)

    @skipUnless(os.getenv("FIELDCV_ROOT") and os.getenv("FIELDCV_PO_ROOT"),
                "requires local train/val data")
    def test_development_denominators(self):
        root, po = (Path(os.environ[v]) for v in ("FIELDCV_ROOT", "FIELDCV_PO_ROOT"))
        seeds = (1103, 1109, 1117, 1123, 1129, 1151, 1153, 1163, 1171, 1181,
                 1201, 1213, 1217, 1223, 1229, 1231, 1237, 1249)
        expected = dict(HX=39, LDC=198, AR=50, PO=209, Lake=157)
        for task in expected:
            for width in ([.5] if task == "Lake" else [.25, .5]):
                for seed in seeds:
                    with self.subTest(task=task, width=width, seed=seed):
                        args = (task, root, po, seed, 16)
                        a, b = (panel(*args, d, width) for d in ("fixed", "complement"))
                        self.assertIsNotNone(a)
                        self.assertIsNotNone(b)
                        for key in a[1]:
                            np.testing.assert_array_equal(a[1][key], b[1][key])
                        for i in (2, 3, 4):
                            np.testing.assert_array_equal(a[i], b[i])
                        m = a[-1]
                        before = m["pre_anchor_objects"]
                        after = expected[task] if width == .5 else before
                        self.assertEqual(m["validation_objects"], after)
                        self.assertEqual(m["dropped_no_anchor"], before - after)
                        self.assertEqual(m["anchor_points"], after)
                        self.assertEqual(len(a[4]), after)


if __name__ == "__main__":
    main()
