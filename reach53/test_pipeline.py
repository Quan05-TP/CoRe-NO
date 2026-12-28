import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from . import pipeline as q
from .archive import put,stamp


class PipelineTest(unittest.TestCase):
    def test_all(self):
        g=q.devices("all",None)
        a=q.devices("0","2,0,3,1")
        b=q.devices("1",None)
        self.assertEqual([k for k,_ in a+b],list(range(8)))
        self.assertEqual(g[4],(4,"4"))
        self.assertEqual(b[0],(4,"0"))
        with self.assertRaises(ValueError):q.devices("0","0,0,2,3")
        with self.assertRaises(ValueError):q.devices("all","0,1,2,3")
        for k,d in g:
            steps=q.program(Path("/scratch"),k)
            self.assertEqual(len(steps),5)
            for j,s in enumerate(steps):
                if j:self.assertEqual(s[3],steps[j-1][1])
                self.assertEqual(s[2],k)
                self.assertFalse(any("answer" in str(item).lower()for item in s))

    def test_gates(self):
        with TemporaryDirectory()as temp:
            r=Path(temp)
            main,aux=q.seals(r)
            put(main,dict(files=[]))
            put(aux,dict(primary=stamp(main)))
            h,a=stamp(main),stamp(aux)
            with patch.object(q,"invoke")as call:
                with self.assertRaises(ValueError):q.reduce(r,"all",h,h)
                with self.assertRaises(ValueError):q.tables(r,a,h)
                with self.assertRaises(FileNotFoundError):q.tables(r,h,a)
                call.assert_not_called()
                q.reduce(r,"1",h,a)
                self.assertEqual(call.call_count,8)
                for k in range(8):
                    for p in q.NAMES:
                        for tick in ("time","fixed"):
                            for folder in ("reduced53a","auxred53a"):
                                put(r/folder/p/f"{k}_{tick}.json",{})
                q.tables(r,h,a)
                self.assertEqual(call.call_count,10)
