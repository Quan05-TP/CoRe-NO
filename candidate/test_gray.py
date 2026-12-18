import collections
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, main
from unittest.mock import patch

import numpy as np

from candidate import gray


class GrayTests(TestCase):
    def test_select(self):
        selected = gray.plan()
        self.assertEqual(selected,gray.plan())
        self.assertEqual(len(set(selected)),64)
        counts = collections.Counter(g for g,_ in selected)
        self.assertEqual(sorted(counts.values()),[10,10,11,11,11,11])
        self.assertEqual(gray.FIRST,250)
        for _,idx in selected:
            self.assertIn(idx,range(20))

    def test_mask(self):
        fields = np.random.default_rng(75).normal(size=(7,128,128))
        x,y = gray._project(fields)
        self.assertEqual(x.shape,(5,20,20))
        self.assertEqual(y.shape,(2,100))
        self.assertFalse(x[:,5:15,5:15].any())
        fields[:5,32:96,32:96] = 451.
        fields[5:] = 987.
        obs,target = gray._project(fields)
        np.testing.assert_array_equal(obs,x)
        np.testing.assert_allclose(target,987.)

    def test_export(self):
        duplicates = set(gray.plan()[:2])
        def synthetic(g,i,n):
            self.assertEqual(n,gray.FRAME*7)
            index = (i-gray.OFFSET)//gray.FRAME
            self.assertEqual(index%gray.SHAPE[1],250)
            value = gray.GROUPS.index(g)*20+index//gray.SHAPE[1]
            if (g,index//gray.SHAPE[1]) in duplicates:
                value = -1.
            return np.full((7,128,128),value,dtype="<f4").tobytes()
        with TemporaryDirectory() as d:
            p=Path(d)
            with patch.object(gray,"_read",synthetic),patch.object(gray,"_header",return_value={}):
                gray.compile_panel(p/"raw",p/"pub",2)
            with np.load(p/"pub/Gray.test.npz") as query,np.load(p/"raw/Gray.test.npz") as raw:
                self.assertEqual(query.files,["readings"])
                self.assertEqual(query["readings"].shape,(64,5,15))
                self.assertEqual(raw["y"].shape,(64,2,100))
                np.testing.assert_array_equal(query["readings"],raw["x"][:,:,gray.panel.MASK])
                meta=json.loads((p/"raw/Gray.source.json").read_bytes())
                self.assertEqual(set(meta["splits"]["test"]["groups"]),set(raw["group"]))
                self.assertEqual(meta["target_frames"],[255,256])
                self.assertEqual(len(meta["duplicate_exclusions"]),1)
                self.assertEqual(len(np.unique(query["readings"][:,0,0])),64)


if __name__=="__main__":
    main()
