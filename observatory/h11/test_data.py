"""Offline H11 sampling checks. Optional disk audit never opens a label NPZ."""
from collections import Counter
import json
import os
from pathlib import Path
import unittest

import numpy as np

from . import data as d


class PublicDraw(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.selection,cls.meta,cls.pins = d.plan()

    def test_freeze_and_exclusions(self):
        self.assertEqual(d.json_digest(self.selection),d.SELECTION)
        self.assertEqual(len(self.pins),976)
        idx,prior = d.index(),d.published()
        self.assertEqual(sum(d.COUNTS.values()),206)
        for task,item in self.selection.items():
            older,_,_ = d.expand(task,prior[task],idx)
            groups = set(item["group"])
            self.assertEqual(len(groups),d.COUNTS[task])
            self.assertEqual(len(older),d.EXCLUDED[task])
            self.assertFalse(older & groups)
            self.assertTrue(set(idx["selection"][task]["group"])<=older)
            self.assertEqual(Counter(item["partition"]),d.PARTITIONS[task])
            self.assertEqual(item["block"],d.h10.blocks(task,item["group"]))
            first = d.maze.FIRST if task=="Maze" else d.legacy.ANCHOR[task]-4
            self.assertEqual(item["observed"]+item["target"],list(range(first,first+7)))
            if task=="RB":
                self.assertEqual(sorted(Counter(item["block"]).values()),[2,2,3,3,4])
                self.assertFalse(set(item["block"]) & set(d.legacy.PILOT+d.legacy.EARLY_TEST))
            else:
                self.assertEqual(item["block"],item["group"])

    def test_maze_partition_and_offsets(self):
        ids = self.selection["Maze"]["group"]
        self.assertEqual(Counter(g.split("-")[2] for g in ids),
                         {"chunk_16":28,"chunk_17":28,"chunk_18":4,"chunk_19":4})
        for g in ids:
            uri,start,size,total,shape = d.maze_range(g)
            self.assertIn("/data/"+g.split("-")[1]+"/",uri)
            frame = (start-d.maze.OFFSET)//d.maze.FRAME
            self.assertEqual(divmod(frame,202),(int(g.split("-")[-1]),50))
            self.assertEqual(shape,(256,256))
            self.assertEqual(size,7*d.maze.FRAME)
            self.assertLessEqual(start+size,total)
        for g in ["Maze-valid-chunk_18-001","Maze-test-chunk_17-002",
                  "Maze-valid-chunk_16-100","Maze-test-chunk_19-00"]:
            with self.assertRaises(ValueError):
                d.maze_range(g)

    def test_bad_history_rejected(self):
        prior = d.published()["CFD"]
        prior["used"]["CFD"] += ","+prior["used"]["CFD"].split(",")[0]
        with self.assertRaisesRegex(ValueError,"duplicate"):
            d.expand("CFD",prior,d.index())

    def test_visibility_on_synthetic_arrays(self):
        for shape in [(128,128),(256,256),(512,128)]:
            h,w = shape
            raw = np.zeros((7,h,w),dtype="<f4")
            raw[:5] = 1
            raw[:5,h//4:3*h//4,w//4:3*w//4] = 77
            raw[5:] = -3
            x,y = d.legacy._project(raw.tobytes(),shape)
            self.assertEqual(x.shape,(5,20,20))
            self.assertEqual(y.shape,(2,100))
            expected = np.ones_like(x)
            expected[:,5:15,5:15] = 0
            np.testing.assert_array_equal(x,expected)
            np.testing.assert_array_equal(y,-3)


@unittest.skipUnless(os.environ.get("H11_DATA"),"set H11_DATA to audit a local export")
class DiskAudit(unittest.TestCase):
    def test_projection_pin_and_lineage(self):
        root = Path(os.environ["H11_DATA"])
        selection,docs,seen = d.plan()
        files = {"selection.json":d.SELECTION,"lineage.json":d.LINEAGE,
                 "source/manifest.json":d.h10.SOURCE_SHA256,
                 "queries/manifest.json":d.QUERIES,"labels/manifest.json":d.LABELS}
        for relative,pin in files.items():
            self.assertEqual(d.h10.digest((root/relative).read_bytes()),pin)
        if os.environ.get("H11_WORK"):
            full,_,seen = d.plan(Path(os.environ["H11_WORK"]),Path("../outputs/ident/external"))
            self.assertEqual(full,selection)
            self.assertEqual(len(seen),8144)
        ledger = json.loads((root/"lineage.json").read_bytes())
        manifest = json.loads((root/"queries"/"manifest.json").read_bytes())
        for task,item in selection.items():
            name = task+".test.npz"
            q = root/"queries"/name
            self.assertEqual(d.h10.entry(task,item["group"],q.read_bytes()),manifest[name])
            with np.load(q,allow_pickle=False) as z:
                self.assertEqual(set(z.files),{"group","x"})
                self.assertEqual(z["group"].tolist(),item["group"])
                self.assertEqual(z["x"].shape,(d.COUNTS[task],5,20,20))
                self.assertFalse(z["x"][:,:,5:15,5:15].any())
                self.assertTrue(np.isfinite(z["x"]).all())
            self.assertEqual([r["group"] for r in ledger["records"][task]],item["group"])
            for row in ledger["records"][task]:
                group = row["group"]
                coords = (d.maze_range(group) if task=="Maze"
                          else d.legacy._range(docs[task],group))
                self.assertEqual(coords[:4],tuple(row[k] for k in ("url","start","size","bytes")))
                self.assertNotIn(row["sha256"],seen)
                seen.add(row["sha256"])


if __name__=="__main__":
    unittest.main()
