"""H9 split checks using artificial inventory data only."""
from collections import Counter
from unittest.mock import patch
import unittest
import numpy as np

from transit import panel9


class Panel9Tests(unittest.TestCase):
    def test_history_guard(self):
        with self.assertRaisesRegex(ValueError,"twelve"):
            panel9.plan([None]*11,"RB")

    def test_sparse_inventory(self):
        files={f"RB-train-rayleigh_benard_Rayleigh_1e7_Prandtl_{i}":dict(shape=[8])
               for i in range(50,76)}
        occupied={f"{stem}-{i:03d}" for j,stem in enumerate(files)
                  for i in range(8 if j<4 else 7 if j<6 else 6 if j==6 else 0)}
        selected,remaining=panel9.panel8.select_rb(files,occupied)
        self.assertEqual(len(set(selected)),64)
        self.assertTrue(occupied.isdisjoint(selected))
        self.assertEqual(sum(n>0 for n in remaining.values()),22)
        counts=Counter(g.rsplit("-",1)[0] for g in selected)
        self.assertEqual(Counter(counts.values()),{1:2, 2:1, 3:16, 4:3})

    def test_duplicate_public_trace(self):
        readings=np.random.default_rng(19).normal(size=(64,5,15))
        panel9.panel7.check_readings([], "Acoustic", readings)
        readings[-1]=readings[0]
        with self.assertRaisesRegex(ValueError,"duplicate"):
            panel9.panel7.check_readings([], "Acoustic", readings)

    def test_overlapping_raw_interval(self):
        def offset(doc,g):
            return "file", 3 if g=="earlier" else 11, 9, 100, (1,1)
        with patch.object(panel9.old,"_range",offset):
            with self.assertRaisesRegex(ValueError,"overlapping"):
                panel9.fresh.disjoint_ranges({"files":{"earlier":{}}},["later"],{"earlier"})
