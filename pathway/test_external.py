"""Offline tests for sampling, exact masking, and archive contents."""
from collections import Counter
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from . import external


class MazeTest(unittest.TestCase):
    def test_selection(self):
        pairs=external.plan()
        self.assertEqual(pairs,external.plan())
        self.assertEqual(len(set(pairs)),64)
        groups=Counter(g for g,_ in pairs)
        self.assertEqual(groups,{"chunk_18":32,"chunk_19":32})
        self.assertTrue(all(0<=i<=99 for _,i in pairs))
        self.assertEqual(external.FIRST,50)

    def test_mask_and_future_independence(self):
        frames=np.random.default_rng(77).standard_normal((7,256,256)).astype("f4")
        x,y=external.project(frames)
        self.assertEqual(x.shape,(5,20,20))
        self.assertEqual(y.shape,(2,100))
        self.assertFalse(x[:,5:15,5:15].any())
        frames[:5,64:192,64:192]=1000.
        frames[5:]=80.
        b,c=external.project(frames)
        np.testing.assert_array_equal(x,b)
        np.testing.assert_allclose(c,80.)
        with self.assertRaises(ValueError):
            external.project(frames[:6])

    def test_window(self):
        def read(g,start,size):
            self.assertEqual(g,external.GROUPS[0])
            self.assertEqual(start,external.OFFSET+(99*202+50)*external.FRAME)
            self.assertEqual(size,7*external.FRAME)
            return np.broadcast_to(np.arange(7,dtype="<f4")[:,None,None],(7,256,256)).tobytes()
        with patch.object(external,"_read",read):
            x,y,_,_=external.sample((external.GROUPS[0],99))
            with self.assertRaises(ValueError):
                external.sample((external.GROUPS[0],100))
        np.testing.assert_array_equal(x[:,0,0],np.arange(5))
        np.testing.assert_array_equal(y[:,0],[5.,6.])

    def test_public_archive(self):
        def mock(pair):
            i=external.plan().index(pair)
            return np.full((5,20,20),i),np.zeros((2,100)),str(i),4567*i
        with TemporaryDirectory() as folder:
            p=Path(folder)
            with patch.object(external,"sample",mock),patch.object(external,"header",return_value={}):
                external.compile_panel(p/"raw",p/"public",2)
            with np.load(p/"raw/Maze.test.npz") as r,np.load(p/"public/Maze.test.npz") as q:
                self.assertEqual(q.files,["readings"])
                self.assertEqual(q["readings"].shape,(64,5,15))
                np.testing.assert_array_equal(q["readings"],r["x"][:,:,external.panel.MASK])
                data=json.loads((p/"raw/Maze.source.json").read_bytes())
                self.assertEqual(set(r["group"]),set(data["splits"]["test"]["ranges"]))
                self.assertEqual(data["block_count"],2)
                self.assertEqual(data["observed_frames"],[50,51,52,53,54])
                self.assertEqual(data["target_frames"],[55,56])
            with self.assertRaises(ValueError):
                external.compile_panel(p,p/"public")


if __name__=="__main__":
    unittest.main()
