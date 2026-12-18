"""Synthetic tests of prior-task exclusions and byte-identical reuse."""
from collections import Counter
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from . import data as d


def _fixture(base):
    ident,chrono,legacy,evolve,out = [base/p for p in ("ident","chrono","legacy","evolve","out")]
    used = set()
    for i,root in enumerate((ident,chrono,legacy)):
        root.mkdir()
        ids = [f"CFD-{k:05d}" for k in range(i*64,i*64+64)]
        used.update(ids)
        key = "ranges_sha256" if i==0 else "ranges"
        m = dict(splits={"test":{key:dict.fromkeys(ids)}})
        (root/"CFD.source.json").write_text(json.dumps(m))
    evolve.mkdir()
    files = dict(CFD={"shape":[10000,21,128,128]})
    original = dict(task="CFD",files=files,exclusions=[],splits={})
    rows = {s:[f"CFD-{i:05d}" for i in range(start,start+n)]
            for s,start,n in (("train",192,192),("val",384,48))}
    rows["test"] = d.old._select("CFD",files,used|set(rows["train"]+rows["val"]))
    parts = {}
    for s,ids in rows.items():
        path = evolve/f"CFD.{s}.npz"
        if s!="test":
            path.write_bytes(b"synthetic opaque archive "+s.encode())
        parts[s] = dict(ranges=dict.fromkeys(ids),count=len(ids),
                        sha256=d.panels.digest(path) if s!="test" else "unopened")
        used.update(ids)
    m = dict(original,splits=parts,test_partition="custom holdout from official train")
    original["test_partition"] = m["test_partition"]
    (evolve/"CFD.source.json").write_text(json.dumps(m))
    return (ident,chrono,legacy,evolve,out),used,(original,rows,{})


class PhaseData(unittest.TestCase):
    def test_exclusion_and_carryover(self):
        def fake(meta,group,folder,reference):
            return np.zeros((5,20,20),"f4"),np.zeros((2,100),"f4"),"digest"
        with TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            args,used,prior = _fixture(Path(tmp))
            out,evolve = args[-1],args[-2]
            with patch.object(d.old,"_plan",return_value=prior), patch.object(d.old,"_sample",fake):
                d.compile_task(*args,"CFD")
                d.compile_task(*args,"CFD")
                info = json.loads((out/"CFD.source.json").read_bytes())
                self.assertEqual(info["excluded_trajectory_count"],len(used))
                for split in ("train","val"):
                    name = f"CFD.{split}.npz"
                    self.assertEqual((out/name).read_bytes(),(evolve/name).read_bytes())
                with np.load(out/"CFD.test.npz",allow_pickle=False) as z:
                    self.assertTrue(used.isdisjoint(z["group"]))
                    self.assertEqual(len(set(z["group"])),64)
                    self.assertEqual(z["x"].shape,(64,5,20,20))
                    self.assertEqual(z["y"].shape,(64,2,100))
                (evolve/"CFD.val.npz").write_bytes(b"modified")
                with self.assertRaisesRegex(ValueError,"invalid development"):
                    d.compile_task(*args,"CFD")

    def test_new_acoustic_and_rb(self):
        acoustic = {f"Acoustic-test-chunk-{k}":{"shape":[100]} for k in range(4)}
        rb = {f"RB-train-rayleigh_benard_Rayleigh_1e{ra}_Prandtl_{pr}":{"shape":[40]}
              for ra in range(6,11) for pr in ("1e-1","2e-1","5e-1","1","2","5","10")}
        for t,files in (("Acoustic",acoustic),("RB",rb)):
            used = set()
            for _ in range(5):
                selected = d.old._select(t,files,used)
                self.assertEqual(len(set(selected)),64)
                self.assertTrue(used.isdisjoint(selected))
                used.update(selected)
                if t=="RB":
                    conditions = Counter(g.rsplit("-",1)[0] for g in selected)
                    self.assertEqual(Counter(conditions.values()),{2:14,3:12})

    def test_stale_test_file_rejected(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"test.npz"
            d._save(path,b"v1")
            with self.assertRaisesRegex(ValueError,"conflicting"):
                d._save(path,b"v2")


if __name__=="__main__":
    unittest.main()
