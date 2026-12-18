"""Test H7 split rules on synthetic ledgers without requests or target values."""
import unittest
from collections import Counter
import numpy as np

from subspace import panel7


class Panel7Tests(unittest.TestCase):
    def test_priority_and_determinism(self):
        files = {f"Acoustic-{part}-acoustic_{i}":dict(shape=[n]) for i in range(2)
                 for part,n in (("valid",16),("train",80),("test",9))}
        used = {f"Acoustic-test-acoustic_{i}-002" for i in range(2)}
        groups = panel7.select("Acoustic",files,used)
        self.assertEqual(len(set(groups)), 64)
        self.assertTrue(used.isdisjoint(groups))
        self.assertEqual(groups, panel7.select("Acoustic",dict(reversed(files.items())),used))
        self.assertEqual(Counter(g.split("-")[1] for g in groups),dict(test=16,valid=32,train=16))
        with self.assertRaisesRegex(ValueError,"disjoint"):
            panel7.select("Acoustic",files,used|{f"Acoustic-train-acoustic_{j}-{i:03d}"
                                               for j in range(2) for i in range(80)})

    def test_rb_valid_condition_coverage(self):
        names = [f"1e8_Prandtl_{j}" for j in range(100,126)] + list(panel7.old.PILOT)
        files = {f"RB-{part}-rayleigh_benard_Rayleigh_{c}":dict(shape=[n])
                 for c in names for part,n in (("valid",1),("train",5),("test",1))}
        groups = panel7.select("RB",files,set())
        counts = Counter(g.split("Rayleigh_")[-1].rsplit("-",1)[0] for g in groups)
        self.assertEqual(set(counts),set(names[:26]))
        self.assertEqual(Counter(counts.values()),{2:14,3:12})
        self.assertEqual(Counter(g.split("-")[1] for g in groups),dict(valid=26,test=26,train=12))
        restricted = {stem:f for stem,f in files.items() if not stem.endswith("Prandtl_100")}
        with self.assertRaisesRegex(ValueError,"26 physical conditions"):
            panel7.select("RB",restricted,set())

    def test_reject_missing_inventory(self):
        with self.assertRaisesRegex(ValueError,"ten prior ledgers"):
            panel7.plan([], "Acoustic")

    def test_reject_exterior_duplicate(self):
        readings = np.arange(64 * 75, dtype="<f4").reshape(64, 5, 15)
        panel7.check_readings([], "Acoustic", readings)
        readings[-1] = readings[0]
        with self.assertRaisesRegex(ValueError, "duplicate H7 exterior"):
            panel7.check_readings([], "Acoustic", readings)


if __name__=="__main__":
    unittest.main()
