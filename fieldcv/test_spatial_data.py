"""No-data tests of shared spatial exclusion and object handling."""
import json
from unittest import TestCase, main
from unittest.mock import patch

import numpy as np
from scipy.spatial import cKDTree

from .spatial_data import load_space


def fixture(lake=False):
    if lake:
        loc = np.column_stack((np.full(24, .5), np.arange(24)/24.))
    else:
        coord = (np.arange(8) + .5) / 8
        loc = np.stack(np.meshgrid(coord, coord), axis=-1).reshape(-1, 2)
    q = np.broadcast_to(loc, (8, len(loc), 2)).copy()
    w = np.ones(q.shape[:2]) / len(loc)
    x = np.broadcast_to(np.arange(8)[:, None, None], (8, 2, 8)).copy()
    field = q[..., :1] + q[..., 1:] * 2. + x[:, :1, :1]
    data = dict(q=q, w=w, x=x, xm=np.ones((8, 2), bool),
                sx=np.zeros((8, 0, 2)), sy=np.zeros((8, 0, 1)))
    s = {k:v[:4].copy() for k,v in data.items()}
    s["y"] = field[:4].copy()
    z = {k:v[4:].copy() for k,v in data.items()}
    return s,z,field[4:].copy(),np.ones(1),np.arange(4,8)


def call(data, task, layout, seed=123):
    with patch("fieldcv.spatial_data.load", return_value=data):
        return load_space(task, None, None, seed, 4, layout)


class SpatialDataTest(TestCase):
    def test_disjoint_points_labels_and_counts(self):
        for task in ("HX", "LDC", "Lake", "AR", "PO"):
            for layout in ("scatter", "block"):
                with self.subTest(task=task, layout=layout):
                    raw = fixture(task == "Lake")
                    s,z,y,sd,g,m = call(raw, task, layout)
                    json.dumps(m, allow_nan=False)
                    self.assertNotIn("y", z)
                    self.assertEqual(len(s["x"]), m["n"])
                    self.assertEqual(len(g), m["validation_objects"])
                    self.assertEqual(np.count_nonzero(z["w"]), m["validation_points"])
                    self.assertEqual(np.count_nonzero(s["w"]), m["support_points"])
                    obs = s["q"][s["w"] > 0]
                    ask = z["q"][z["w"] > 0]
                    dist = cKDTree(obs).query(ask)[0]
                    self.assertGreater(dist.min(), 1.e-6)
                    self.assertAlmostEqual(m["gap_median"], np.median(dist))
                    for d,v in [(s,s["y"]),(z,y)]:
                        valid = d["w"] > 0
                        expected = d["q"][...,0]+2*d["q"][...,1]+d["x"][:,:1,0]
                        np.testing.assert_allclose(v[...,0][valid], expected[valid])
                        np.testing.assert_allclose(d["w"].sum(1), 1.)
                        self.assertFalse((d["q"][~valid]!=0).any())
                        self.assertFalse((v[~valid]!=0).any())
                    np.testing.assert_array_equal(g,z["x"][:,0,0])
                    np.testing.assert_array_equal(sd,1.)

    def test_geometry_ignores_labels(self):
        raw = fixture()
        a = call(raw, "HX", "scatter")
        raw[0]["y"] *= 3.
        raw[2][:] = 77.
        b = call(raw, "HX", "scatter")
        for i in (0,1):
            np.testing.assert_array_equal(a[i]["q"], b[i]["q"])
            np.testing.assert_array_equal(a[i]["w"], b[i]["w"])
        self.assertEqual(a[-1],b[-1])

    def test_filter_padding_drop_and_tolerance(self):
        raw = fixture(True)
        s,z=raw[:2]
        s["q"][0,:,1] = .9
        z["q"][0,:,1] = .2
        z["w"][2,14:]=0
        s["q"][2,3,1] = .5-1.e-7
        z["q"][1,14,1] = .5+1.e-7
        _,query,truth,_,groups,meta=call(raw,"Lake","block")
        self.assertEqual(meta["dropped_references"],1)
        self.assertGreater(meta["boundary_duplicates"],0)
        np.testing.assert_array_equal(groups,[5,6,7])
        self.assertFalse(query["q"][query["w"]==0].any())
        self.assertFalse(truth[query["w"]==0].any())

    def test_invalid_layout(self):
        with self.assertRaises(ValueError):
            call(fixture(),"HX","bad")


if __name__=="__main__":
    main()
