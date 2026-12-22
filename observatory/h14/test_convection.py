"""Synthetic H14 RB packing, no network or score access."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from contextlib import nullcontext
import json
import numpy as np

from observatory.h14 import convection as c


class Convection(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.doc, cls.files = c.plan()

    def test_fresh_ids(self):
        s = self.doc["group"]
        self.assertEqual({k:len(v) for k,v in s.items()}, c.COUNTS)
        self.assertEqual(len(set().union(*s.values())), sum(c.COUNTS.values()))
        self.assertEqual(len(s["test"]), 50)
        self.assertTrue(set(s["test"]).isdisjoint(set().union(*c.h13.plan()[0]["group"].values())))
        self.assertTrue(set(self.doc["test_conditions"]).isdisjoint(self.doc["development_conditions"]))
        self.assertEqual(self.doc["previous_ids"]+len(s["test"]), 1750)
        self.assertEqual(self.doc["frames"], [60,68,76,84,*range(92,101)])
        self.assertEqual(self.doc["targets"], [101,102])

    def test_disjoint_ranges(self):
        for f in self.files.values():
            n = f["shape"][0]
            ranges = sorted(c._range(f,i,j) for i in range(n) for j in range(6))
            self.assertTrue(all(start+size <= nxt for (start,size),(nxt,_) in zip(ranges,ranges[1:])))
            self.assertLessEqual(sum(ranges[-1]), f["bytes"])
            with self.assertRaises(ValueError):
                c._range(f,n,0)
            self.assertEqual(c._range(f,0,0), (16777216+92*c.h13.FRAME, 11*c.h13.FRAME))
            self.assertEqual(c._range(f,0,1), (
                (4211081216 if n == 40 else 553648128)+92*c.h13.FRAME*2, 18*c.h13.FRAME))

    def test_retry_starts_at_verified_prefix(self):
        class Reply:
            status_code = 206

            def __init__(self, span, data):
                self.headers = {"Content-Range":"bytes "+span+"/120"}
                self.data = data

            def iter_content(self, _):
                yield self.data

        replies = [nullcontext(Reply("10-18", b"bad")),
                   nullcontext(Reply("10-17", b"abc")),
                   nullcontext(Reply("13-17", b"defgh"))]
        with patch.object(c.requests, "get", side_effect=replies) as request, patch.object(c.time, "sleep"):
            self.assertEqual(c._read_window({"url":"unused", "bytes":120}, 10, 8), b"abcdefgh")
            spans = [x.kwargs["headers"]["Range"] for x in request.call_args_list]
            self.assertEqual(spans, ["bytes=10-17", "bytes=10-17", "bytes=13-17"])

    def test_export_separates_future(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            g = self.doc["group"]["test"][0]
            stem, member = g.rsplit("-",1)
            for j in range(6):
                f = self.files[stem]
                start, size = c._range(f, int(member), j)
                x = np.full((9 if j<2 else 1, 2 if j==1 else 1, 20, 20), j+1, dtype="f4")
                x[...,5:15,5:15] = 0
                kw = dict(y=np.full((2,100), -2, "f4")) if j == 0 else {}
                bits = c.io.pack(x=x, start=start, size=size, sha256="a"*64, **kw)
                path = root/"tmp"/(g+f".{j}.npz")
                c.io.save(path,bits)
                c.io.save(path.with_suffix(".sha256"), c.io.digest(bits).encode())
            c._assemble(root,self.files,"test",[g])
            c.h13._verify(root,"test",[g])
            with np.load(root/"test.npz") as obs:
                self.assertEqual(set(obs.files), {"x","group","block"})
                x = obs["x"]
                self.assertEqual(x.shape,(1,13,3,20,20))
                self.assertTrue((x[:,4:,0,0,0] == 1).all())
                self.assertTrue((x[:,4:,1:,0,0] == 2).all())
                self.assertFalse(x[:,:4,1:].any())
                self.assertFalse(x[...,5:15,5:15].any())
                np.testing.assert_array_equal(x[0,:4,0,0,0], np.arange(3,7))
            with np.load(root/"labels/test.npz") as target:
                self.assertTrue((target["y"] == -2).all())
            manifest = json.loads((root/"test.json").read_bytes())
            self.assertEqual(set(manifest["files"]), {"test.npz","labels/test.npz"})
            (root/"labels/test.npz").write_bytes(b"corrupt")
            with self.assertRaises(ValueError):
                c.h13._verify(root,"test",[g])
