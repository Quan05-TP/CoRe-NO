"""Synthetic tests of selection, range slicing and safe resumption."""
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from . import data as d


class ExtractTests(unittest.TestCase):
    def test_unseen_balanced_custom_test(self):
        files = {f"RB-train-rayleigh_benard_Rayleigh_1e{ra}_Prandtl_{pr}":{"shape":[40]}
                 for ra in range(6,11) for pr in ("1e-1","2e-1","5e-1","1","2","5","10")}
        used = {f"{s}-{i:03d}" for s in files for i in range(18)}
        chosen = d._select("RB",files,used)
        self.assertEqual(len(set(chosen)),64)
        self.assertTrue(used.isdisjoint(chosen))
        count = Counter(g.rsplit("-",1)[0].split("Rayleigh_")[-1] for g in chosen)
        self.assertEqual(Counter(count.values()),{2:14,3:12})
        self.assertFalse(set(count).intersection(d.PILOT+d.EARLY_TEST))
        self.assertEqual(chosen,d._select("RB",dict(reversed(list(files.items()))),used))

    def test_acoustic_official_split(self):
        files = {f"Acoustic-{sub}-file":{"shape":[100]} for sub in ("train","valid","test")}
        used = {f"Acoustic-test-file-{i:03d}" for i in range(36)}
        chosen = d._select("Acoustic",files,used)
        self.assertTrue(all(g.startswith("Acoustic-test-") for g in chosen))
        self.assertEqual(len(set(chosen)-used),64)
        with self.assertRaisesRegex(ValueError,"insufficient"):
            d._select("Acoustic",files,used|set(chosen))

    def test_hidden_before_averaging(self):
        for h,w in ((128,128),(256,256),(512,128)):
            frames = np.broadcast_to(np.arange(7,dtype="<f4")[:,None,None],(7,h,w)).copy()
            frames[:5,h//4:3*h//4,w//4:3*w//4] = np.nan
            x,y = d._project(frames.tobytes(),(h,w))
            self.assertEqual(x.shape,(5,20,20))
            self.assertEqual(y.shape,(2,100))
            self.assertFalse(x[:,d.panels.CORE].any())
            np.testing.assert_array_equal(x[:,0,0],np.arange(5))
            np.testing.assert_array_equal(y[:,0],[5,6])

    def test_contiguous_range_anchor_and_cache(self):
        f = dict(shape=[10000,21,128,128],bytes=d.grid.SIZE,url=d.grid.CFD,offset=13762562048)
        m = dict(task="CFD",files={"CFD":f})
        g = "CFD-00001"
        url,start,size,total,shape = d._range(m,g)
        self.assertEqual(start,f["offset"]+(21+6)*65536)
        self.assertEqual(size,7*65536)
        raw = np.arange(7*128*128,dtype="<f4").tobytes()
        ref = d.grid._sha(raw[2*65536:5*65536])
        with TemporaryDirectory() as tmp, patch.object(d,"_request",return_value=raw) as fetch:
            a = d._sample(m,g,Path(tmp),ref)
            b = d._sample(m,g,Path(tmp),ref)
            for i in range(2):
                np.testing.assert_array_equal(a[i],b[i])
            fetch.assert_called_once_with(url,start,size,total)
            with self.assertRaisesRegex(ValueError,"changed shared frame"):
                d._sample(m,g,Path(tmp),"wrong")


if __name__=="__main__":
    unittest.main()
