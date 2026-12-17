"""Synthetic checks for the zero-observation and one-anchor estimators."""
from pathlib import Path
from unittest import TestCase, main
from unittest.mock import patch

import numpy as np

from . import conditional as model
from . import data
from .test_continuation import fixture


ZERO = ("kernel", "contrast", "response")
UPDATE = ("none", "offset", "stationary", "diagonal", "modes", "hybrid")
BASE = ("kernel", "response")


def sample(aligned=False):
    s, z = fixture(aligned)
    rng = np.random.default_rng(77)
    # A shared withheld half-slab, with an anchor on its observed side.
    s["q"][..., 0] *= .45
    z["q"][..., 0] = .55 + .45 * z["q"][..., 0]
    aq = rng.random((len(z["x"]), 1, 2))
    aq[..., 0] *= .45
    return s, z, dict(aq=aq, ay=rng.normal(size=(len(aq), 1, 2)))


class ConditionalTest(TestCase):
    def predictions(self, s, z, anchor=None):
        args = dict(z, **(anchor or {}))
        out = {}
        for arm, field, meta in model.evaluate(s, args, 2, anchored=anchor is not None):
            self.assertNotIn(arm, out)
            self.assertEqual(meta["steps"], 320)
            self.assertEqual(field.shape, z["q"].shape[:2] + (s["y"].shape[-1],))
            self.assertTrue(np.isfinite(field).all())
            out[arm] = field
        names = ZERO if anchor is None else [b+"_"+u for b in BASE for u in UPDATE]
        self.assertCountEqual(out, names)
        return out

    def test_constants_and_hidden_values(self):
        for aligned in (True, False):
            s, z, anchor = sample(aligned)
            for obj in (s, z):
                obj["xm"][:, -1] = False
            expected = {**self.predictions(s, z), **self.predictions(s, z, anchor)}
            for obj in (s, z):
                obj["x"][:, -1] = np.nan
                for key in ("sx", "sy"):
                    obj[key][:, 1::2] = np.nan
            for key in ("q", "y"):
                s[key][s["w"] == 0] = np.nan
            for choice in (None, anchor):
                for arm, y in self.predictions(s, z, choice).items():
                    with self.subTest(aligned=aligned, arm=arm):
                        np.testing.assert_allclose(y, expected[arm], atol=1.e-9)
            s["y"][s["w"] > 0] = anchor["ay"][:] = [3., -8.]
            for choice in (None, anchor):
                for arm, y in self.predictions(s, z, choice).items():
                    with self.subTest(aligned=aligned, arm=arm):
                        np.testing.assert_allclose(y, np.broadcast_to([3., -8.], y.shape))

    def test_measurement_is_object_local_and_none_matches_zero(self):
        s, z, anchor = sample()
        zero = self.predictions(s, z)
        original = self.predictions(s, z, anchor)
        jump = np.array([12., -7.])
        anchor["ay"][1] += jump
        changed = self.predictions(s, z, anchor)
        for name in BASE:
            for result in (original, changed):
                np.testing.assert_allclose(result[name+"_none"], zero[name], atol=1.e-10)
            key = name+"_offset"
            np.testing.assert_allclose(changed[key][1], original[key][1] + jump)
        for name, field in changed.items():
            np.testing.assert_allclose(field[[0, 2]], original[name][[0, 2]], atol=1.e-10)
        for bad in (anchor, dict(y=anchor["ay"])):
            with self.assertRaises(ValueError):
                list(model.evaluate(s, dict(z, **bad), 2))
        with self.assertRaises(ValueError):
            list(model.evaluate(s, dict(z, **anchor, y=anchor["ay"]), 2, True))

    def test_response_atoms_exclude_object_and_shared_site(self):
        def physical(s, z):
            state, atoms, _, _ = model.inputs(s, z, 2)
            return atoms * state["sd"] + state["mu"]

        for layout in ("aligned", "disjoint", "alternating"):
            s, z, _ = sample(layout != "disjoint")
            if layout == "alternating":
                s["q"][::2, :, 1] *= .9
            expected = physical(s, z)
            s["y"][1] += 30.
            # Only fully aligned calibration promises site exclusion. The
            # alternating grid has repeated sites within each phase.
            if layout == "aligned":
                s["y"][:, 2] -= 50.
            actual = physical(s, z)
            with self.subTest(layout=layout):
                np.testing.assert_allclose(actual[:, 1, 2], expected[:, 1, 2], atol=1.e-6)
                self.assertGreater(np.max(abs(actual - expected)), .01)

    def test_edges_exclude_same_object_and_loader_excludes_group(self):
        s, z, _ = sample()
        # Repeated group and repeated entity are distinct reasons to reject.
        groups = np.array([0, 0, 1, 2, 3, 4])
        entities = [0, 1, 2, 2, 3, 4]
        cache = (s, groups, entities, z, np.zeros((3, 5, 2)), np.ones(2), np.arange(6, 9))
        with patch.object(data, "_cached", return_value=cache):
            ref = data.load("HX", Path("."), None, 147, 4)[0]
            with self.assertRaises(ValueError):
                data.load("HX", Path("."), None, 147, 5)
        ids = [np.flatnonzero(s["x"][:, 0, 0] == row[0, 0]).item() for row in ref["x"]]
        self.assertEqual(len(set(groups[ids])), 4)
        self.assertEqual(len({entities[i] for i in ids}), 4)
        state, _, _, dx = model.inputs(ref, z, 2)
        idx, affinity = model.edges(state["q"], dx)
        obj = np.repeat(groups[ids], state["q"].shape[1])
        self.assertTrue((obj[idx] != obj).all())
        self.assertTrue(((affinity > 0.) & (affinity <= 1.)).all())


if __name__ == "__main__":
    main()
