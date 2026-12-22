"""H12 offline checks. The optional export audit never reads a response archive."""
from collections import Counter
import json
import os
from pathlib import Path
import unittest

import numpy as np

from . import data as d


class PublicSelection(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.selection, cls.metadata, cls.hashes = d.plan()
        cls.h11 = d.prev.plan()[0]

    def test_history_and_windows(self):
        self.assertEqual(d.json_digest(self.selection), d.SELECTION)
        self.assertEqual(len(self.hashes), 1182)
        self.assertEqual(set(self.selection), {"Acoustic", "CFD", "Maze", "RB"})
        prior, idx = d.prev.published(), d.prev.index()
        for task, item in self.selection.items():
            old, _, _ = d.prev.expand(task, prior[task], idx)
            old.update(self.h11[task]["group"])
            self.assertEqual(item["known_ids"], len(old))
            self.assertEqual(item["excluded"], d.EXCLUDED[task])
            self.assertEqual(item["eligible"], d.AVAILABLE[task])
            self.assertEqual(len(item["group"]), 64)
            self.assertEqual(len(set(item["group"])), 64)
            self.assertFalse(old.intersection(item["group"]))
            self.assertEqual(item["partition"], ["valid" if task == "Maze" else "train"] * 64)
            self.assertEqual(item["block"], d.h10.blocks(task, item["group"]))
            start = d.prev.maze.FIRST if task == "Maze" else d.legacy.ANCHOR[task] - 4
            self.assertEqual(item["observed"], list(range(start, start + 5)))
            self.assertEqual(item["target"], [start + 5, start + 6])

    def test_previous_rb_conditions_and_maze_chunks(self):
        rb = self.selection["RB"]
        self.assertEqual(rb["excluded"] - rb["known_ids"], 135)
        self.assertEqual(set(rb["block"]), set(d.RB_CASES))
        self.assertEqual(sorted(Counter(rb["block"]).values()), [12, 13, 13, 13, 13])
        self.assertTrue(set(rb["block"]) <= set(d.legacy.PILOT + d.legacy.EARLY_TEST))
        self.assertTrue(all(g.startswith("RB-train-") for g in rb["group"]))
        maze = self.selection["Maze"]
        self.assertEqual(Counter(g.rsplit("-", 1)[0] for g in maze["group"]),
                         {"Maze-valid-chunk_16": 32, "Maze-valid-chunk_17": 32})

    def test_tampered_draw_prevents_retrieval(self):
        import copy
        changed = copy.deepcopy(self.selection)
        changed["Acoustic"]["group"][0] = self.h11["Acoustic"]["group"][0]
        with self.assertRaisesRegex(ValueError, "selection changed"):
            d.fetch(changed, self.metadata, self.hashes, Path("."), 1)

    def test_synthetic_hidden_values_never_reach_queries(self):
        for shape in [(128, 128), (256, 256), (512, 128)]:
            h, w = shape
            raw = np.ones((7, h, w), dtype="<f4")
            raw[:5, h//4:3*h//4, w//4:3*w//4] = 7
            raw[5:] = -3
            x, y = d.legacy._project(raw.tobytes(), shape)
            expected = np.ones((5, 20, 20), dtype=np.float32)
            expected[:, 5:15, 5:15] = 0
            np.testing.assert_array_equal(x, expected)
            np.testing.assert_array_equal(y, np.full((2, 100), -3))


@unittest.skipUnless(os.environ.get("H12_DATA"), "set H12_DATA to audit an export")
class Export(unittest.TestCase):
    def test_physical_files_and_lineage(self):
        root = Path(os.environ["H12_DATA"])
        selection, metadata, seen = d.plan()
        expected = {"selection.json": d.SELECTION, "lineage.json": d.LINEAGE,
                    "source/manifest.json": d.h10.SOURCE_SHA256,
                    "queries/manifest.json": d.QUERIES, "labels/manifest.json": d.LABELS}
        for fname, pin in expected.items():
            self.assertEqual(d.h10.digest((root / fname).read_bytes()), pin)
        projected = set()
        if os.environ.get("H12_WORK"):
            ident = Path(os.environ.get("H12_IDENT", "../outputs/ident/external"))
            work = Path(os.environ["H12_WORK"])
            original, _, archive = d.plan(work, ident)
            self.assertEqual(original, selection)
            self.assertEqual(len(archive), 8350)
            self.assertTrue(seen <= archive)
            seen = archive
            h10_queries = "780b44b990c2bff3faca86adbfcf12fa877a4aea78042313473f897d87d704e0"
            for panel, pin in (("h10_data", h10_queries), ("h11_data", d.prev.QUERIES)):
                folder = work / panel / "queries"
                data = (folder / "manifest.json").read_bytes()
                self.assertEqual(d.h10.digest(data), pin)
                for name, record in json.loads(data).items():
                    self.assertEqual(d.h10.digest((folder / name).read_bytes()), record["sha256"])
                    with np.load(folder / name, allow_pickle=False) as old:
                        projected.update(d.h10.digest(x.tobytes()) for x in old["x"])
            self.assertEqual(len(projected), 462)
        source = json.loads((root / "source/manifest.json").read_bytes())
        self.assertEqual(len(source), 6)
        for name, row in source.items():
            self.assertEqual(d.h10.digest((root / "source" / name).read_bytes()), row["sha256"])
            self.assertFalse(set(row["group"]).intersection(selection[row["task"]]["group"]))
        lineage = json.loads((root / "lineage.json").read_bytes())
        queries = json.loads((root / "queries/manifest.json").read_bytes())
        labels = json.loads((root / "labels/manifest.json").read_bytes())
        for task, item in selection.items():
            name = task + ".test.npz"
            path = root / "queries" / name
            self.assertEqual(d.h10.entry(task, item["group"], path.read_bytes()), queries[name])
            self.assertEqual(labels[name]["group"], item["group"])
            self.assertEqual(labels[name]["block"], item["block"])
            with np.load(path, allow_pickle=False) as z:
                self.assertEqual(set(z.files), {"x", "group"})
                self.assertEqual(z["group"].tolist(), item["group"])
                self.assertEqual(z["x"].shape, (64, 5, 20, 20))
                self.assertFalse(z["x"][:, :, 5:15, 5:15].any())
                self.assertTrue(np.isfinite(z["x"]).all())
                for x in z["x"]:
                    pin = d.h10.digest(x.tobytes())
                    self.assertNotIn(pin, projected)
                    projected.add(pin)
            records = lineage["records"][task]
            self.assertEqual([r["group"] for r in records], item["group"])
            for row in records:
                g = row["group"]
                coords = (d.maze_range(g) if task == "Maze" else d.legacy._range(metadata[task], g))
                self.assertEqual(coords[:4], tuple(row[k] for k in ("url", "start", "size", "bytes")))
                self.assertNotIn(row["sha256"], seen)
                seen.add(row["sha256"])


if __name__ == "__main__":
    unittest.main()
