"""Simulate both holdouts and make access to H1 labels fail."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from . import confirm as h2, test_data


def _fixture(root):
    args,used,prior = test_data._fixture(root)
    *sources,first = args
    first.mkdir()
    with patch.object(h2.old,"_plan",return_value=prior):
        expected,h1 = h2.data._plan(*sources,"CFD")
    path = first/"CFD.test.npz"
    np.savez(path,group=h1,y=np.array([None],object))
    for s in ("train","val"):
        name = f"CFD.{s}.npz"
        (first/name).write_bytes((sources[-1]/name).read_bytes())
    expected["splits"]["test"] = dict(count=len(h1),ranges=dict.fromkeys(h1),
                                       sha256=h2.panels.digest(path))
    (first/"CFD.source.json").write_text(json.dumps(expected))
    return (*args,root/"second"),used|set(h1),prior


class ConfirmationTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.args,self.used,prior = _fixture(self.root)
        stub = patch.object(h2.old,"_plan",return_value=prior)
        stub.start()
        self.addCleanup(stub.stop)

    def test_disjoint_reproducible_and_resumable(self):
        first,out = self.args[-2:]
        calls = {}
        def fake(meta,g,folder,ref):
            calls[g] = calls.get(g,0)+1
            if len(calls)==1 and calls[g]==1:
                raise RuntimeError("retry")
            return np.zeros((5,20,20),"f4"),np.zeros((2,100),"f4"),"pin"
        with patch.object(h2.old,"_sample",fake), redirect_stdout(StringIO()):
            h2.compile_task(*self.args,"CFD",workers=1)
            self.assertEqual(sum(calls.values()),65)
            h2.compile_task(*self.args,"CFD",workers=2)
        for s in ("train","val"):
            name = f"CFD.{s}.npz"
            self.assertEqual((out/name).read_bytes(),(first/name).read_bytes())
        with np.load(out/"CFD.test.npz",allow_pickle=False) as z:
            self.assertEqual(len(set(z["group"])),64)
            self.assertTrue(self.used.isdisjoint(z["group"]))
            self.assertEqual(z["x"].shape,(64,5,20,20))
            self.assertEqual(z["y"].shape,(64,2,100))
        meta = json.loads((out/"CFD.source.json").read_bytes())
        self.assertEqual(meta["excluded_trajectory_count"],len(self.used))
        self.assertEqual(meta["exclusions"][-1],h2.panels.digest(first/"CFD.source.json"))

    def test_h1_trajectory_order_must_match(self):
        first = self.args[-2]
        file = first/"CFD.test.npz"
        with np.load(file,allow_pickle=False) as z:
            groups = z["group"][::-1]
        np.savez(file,group=groups)
        source = first/"CFD.source.json"
        meta = json.loads(source.read_bytes())
        meta["splits"]["test"]["sha256"] = h2.panels.digest(file)
        source.write_text(json.dumps(meta))
        with self.assertRaisesRegex(ValueError,"H1 group order"):
            h2.compile_task(*self.args,"CFD")

    def test_development_change_rejected(self):
        (self.args[-2]/"CFD.train.npz").write_bytes(b"modified")
        with self.assertRaisesRegex(ValueError,"invalid development"):
            h2.compile_task(*self.args,"CFD")


if __name__=="__main__":
    unittest.main()
