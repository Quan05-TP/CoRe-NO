"""Offline H8 allocation checks. These tests use no remote data or labels."""
from collections import Counter
import unittest

from pathway import panel8


class Panel8Tests(unittest.TestCase):
    def files(self):
        return {f"RB-{s}-rayleigh_benard_Rayleigh_1e7_Prandtl_{i}": dict(shape=[n])
                for s, n in (("test", 1), ("valid", 1), ("train", 5))
                for i in range(30, 56)}

    def test_unchanged_when_all_strata_available(self):
        files = self.files()
        chosen, n = panel8.select_rb(files, set())
        self.assertEqual(chosen, panel8.panel7.select("RB", files, set()))
        self.assertEqual(len(n), 26)
        self.assertEqual(set(n.values()), {7})
        self.assertEqual(Counter(i.split("-")[1] for i in chosen),
                         {"test":26, "valid":26, "train":12})

    def test_exhausted_strata_preserve_remaining_samples(self):
        files = self.files()
        used = {f"{stem}-{i:03d}" for stem, metadata in files.items()
                for i in range(metadata["shape"][0])
                if stem.endswith(("_30","_31","_32"))}
        short = "RB-valid-rayleigh_benard_Rayleigh_1e7_Prandtl_32-000"
        used.remove(short)
        files["RB-train-rayleigh_benard_Rayleigh_1e6_Prandtl_1"] = dict(shape=[100])
        chosen, n = panel8.select_rb(files, used)
        self.assertEqual(chosen, panel8.select_rb(dict(reversed(files.items())), used)[0])
        self.assertTrue(used.isdisjoint(chosen))
        self.assertEqual(len(chosen), 64)
        self.assertEqual(len(set(chosen)), 64)
        self.assertEqual(n["1e7_Prandtl_30"], 0)
        self.assertEqual(n["1e7_Prandtl_31"], 0)
        self.assertEqual(n["1e7_Prandtl_32"], 1)
        self.assertIn(short, chosen)
        self.assertNotIn("1e6_Prandtl_1", n)
        by_condition = Counter(g.rsplit("-", 1)[0].split("Rayleigh_")[-1] for g in chosen)
        self.assertEqual(Counter(by_condition.values()), {1:1, 2:6, 3:17})

    def test_guard_inventory_and_history(self):
        files = self.files()
        with self.assertRaisesRegex(ValueError, "inventory"):
            panel8.select_rb({s:v for s,v in files.items() if not s.endswith("_30")}, set())
        with self.assertRaisesRegex(ValueError, "insufficient"):
            panel8.select_rb(files, {f"{stem}-{i:03d}" for stem,f in files.items()
                                     for i in range(f["shape"][0])})
        with self.assertRaisesRegex(ValueError, "eleven"):
            panel8.plan([None]*10, "Acoustic")
