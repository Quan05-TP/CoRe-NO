"""Synthetic unit tests. Supply H10_DATA for a pre-score metadata audit."""
import json
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np

from observatory import data


class Checks(unittest.TestCase):
    def test_public_index(self):
        from observatory import replay
        doc = json.loads(replay.INDEX.read_bytes())
        replay.validate(doc)
        self.assertEqual(doc["manifests"]["source"],data.SOURCE_SHA256)
        for task,info in doc["tasks"].items():
            sel = doc["selection"][task]
            self.assertEqual(sel["block"],data.blocks(task,sel["group"]))
            self.assertEqual(len(set(sel["block"])),18 if task=="RB" else 64)
            for group,_ in info["records"]["test"]:
                url,_,size,total,shape = data.byte_range(info,group)
                self.assertEqual(size,7*shape[0]*shape[1]*4)
                self.assertTrue(0 < size < total)
                self.assertTrue(url.startswith("https://"))
        doc["tasks"]["RB"]["records"]["test"].reverse()
        with self.assertRaisesRegex(ValueError,"trajectory order"):
            replay.validate(doc)

    def test_blind_mask(self):
        z = np.arange(3*7*20*20, dtype="f4").reshape(3,7,20,20)
        x,y = data.split_window(z)
        self.assertEqual(x.shape,(3,5,20,20))
        self.assertEqual(y.shape,(3,2,100))
        self.assertFalse(x[:,:,5:15,5:15].any())
        np.testing.assert_array_equal(y,z[:,5:,5:15,5:15].reshape(3,2,100))
        z[:,:5,5:15,5:15] = -9999
        z[:,5:] = -7777
        other,_ = data.split_window(z)
        np.testing.assert_array_equal(x,other)
        self.assertFalse(np.shares_memory(x,z))
        self.assertFalse(np.shares_memory(y,z))

    def test_shape_and_numerics(self):
        with self.assertRaises(ValueError):
            data.split_window(np.ones((4,6,20,20)))
        with self.assertRaises(ValueError):
            data.split_window(np.full((4,7,20,20),np.nan))

    def test_blocks(self):
        a = "RB-train-rayleigh_benard_Rayleigh_1e6_Prandtl_5-"
        b = "RB-test-rayleigh_benard_Rayleigh_1e8_Prandtl_2e-1-"
        ids = [a+"001",b+"000",a+"017"]
        self.assertEqual(data.blocks("RB",ids),["1e6_Prandtl_5","1e8_Prandtl_2e-1","1e6_Prandtl_5"])
        self.assertEqual(data.blocks("CFD",["CFD-01234"]),["CFD-01234"])

    def test_no_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"unit.json"
            data.save(path,b"good")
            data.save(path,b"good")
            with self.assertRaises(ValueError):
                data.save(path,b"changed")
            self.assertEqual(path.read_bytes(),b"good")

    @unittest.skipUnless(os.environ.get("H10_DATA"),"optional on-disk audit")
    def test_export(self):
        root = Path(os.environ["H10_DATA"])
        self.assertEqual(data.digest((root/"selection.json").read_bytes()),data.SELECTION_SHA256)
        self.assertEqual(data.digest((root/"source"/"manifest.json").read_bytes()),data.SOURCE_SHA256)
        selection = json.loads((root/"selection.json").read_bytes())
        old = set()
        for folder,expected in (("source",6),("queries",4)):
            meta = json.loads((root/folder/"manifest.json").read_bytes())
            self.assertEqual(len(meta),expected)
            for name,record in meta.items():
                task,split,ext = name.split(".")
                self.assertIn(task,data.ALL)
                self.assertEqual(ext,"npz")
                path = root/folder/name
                self.assertEqual(data.digest(path.read_bytes()),record["sha256"])
                with np.load(path,allow_pickle=False) as z:
                    groups = z["group"].tolist()
                    n = len(groups)
                    self.assertEqual(n,{"train":192,"val":48,"test":64}[split])
                    self.assertEqual(len(set(groups)),n)
                    self.assertFalse(old.intersection(groups))
                    old.update(groups)
                    self.assertEqual(record["block"],data.blocks(task,groups))
                    self.assertEqual(record["group"],groups)
                    self.assertEqual(z["x"].shape,(n,5,20,20))
                    self.assertFalse(z["x"][:,:,5:15,5:15].any())
                    self.assertTrue(np.isfinite(z["x"]).all())
                    if folder=="queries":
                        self.assertEqual(set(z.files),{"x","group"})
                        self.assertEqual(selection[task]["group"],groups)
                        self.assertEqual(len(set(record["block"])),18 if task=="RB" else 64)
                    else:
                        self.assertNotEqual(task,"Maze")
                        self.assertEqual(set(z.files),{"x","y","group"})
                        self.assertEqual(z["y"].shape,(n,2,100))


if __name__ == "__main__":
    unittest.main()
