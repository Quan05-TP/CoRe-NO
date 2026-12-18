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

        self.assertFalse(set(pairs).intersection(external.h8.plan()))
        self.assertEqual(len(external.exclusion()[1]),64)

    def test_archived_hash_is_forbidden(self):
        old_pin=next(iter(external.exclusion()[1]))
        indexes={p:i for i,p in enumerate(external.plan())}
        def mock(pair):
            i=indexes[pair]
            pin=old_pin if i==0 else str(i)
            return np.full((5,20,20),i),np.zeros((2,100)),pin,i
        with TemporaryDirectory() as folder:
            p=Path(folder)
            with patch.object(external,"sample",mock),patch.object(external,"header",return_value={}):
                with self.assertRaisesRegex(ValueError,"reused H8"):
                    external.compile_panel(p/"raw",p/"public",2)
            self.assertFalse((p/"public/Maze.test.npz").exists())

    def test_public_archive(self):
        indexes={p:i for i,p in enumerate(external.plan())}
        def mock(pair):
            i=indexes[pair]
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
                self.assertEqual(data["excluded_trajectory_count"],64)
                self.assertEqual(data["observed_frames"],[50,51,52,53,54])
                self.assertEqual(data["target_frames"],[55,56])
            with self.assertRaises(ValueError):
                external.compile_panel(p,p/"public")


if __name__=="__main__":
    unittest.main()
