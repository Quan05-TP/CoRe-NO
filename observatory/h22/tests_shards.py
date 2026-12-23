import unittest
from pathlib import Path
import tempfile
from . import shards as S

class Tests(unittest.TestCase):
    def test_capacity(self):
        for n in [1,8]:
            sums=[]
            for s in range(n):
                cells=[(i,j,k)for i in range(2)for j in range(2)
                     for k in range(12)if S.development(s,n,i,j,k)]
                self.assertEqual(len(cells),48//n)
                sums+=cells
            self.assertEqual(len(set(sums)),48)
            for k in range(8):
                picks=[s for s in range(n)if S.trial(s,n,k)]
                self.assertEqual(picks,[k%n])

    def test_state(self):
        with tempfile.TemporaryDirectory()as tmp:
            p=Path(tmp)/"run"
            f=p/"allocation.json"
            S.allocation(f,8)
            S.allocation(f,8)
            with self.assertRaises(ValueError):S.allocation(f,1)
            with S.exclusive(p,3):
                with S.exclusive(p,4):pass
                with self.assertRaises(OSError):
                    with S.exclusive(p,3):pass
            with S.exclusive(p,3):pass

    def test_inputs(self):
        for a,b in [(-1,1),(8,8),(2,3),(1,1)]:
            with self.assertRaises(ValueError):S.validate(a,b)
