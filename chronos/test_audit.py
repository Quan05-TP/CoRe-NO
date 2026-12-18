"""Score only locally created synthetic inputs."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from . import audit as a, report


def _fixture(base):
    root,raw = base/"work",base/"raw"
    (root/"pred").mkdir(parents=True)
    raw.mkdir()
    tasks,arms,seeds = ["CFD","Acoustic"],["Algo","Base"],list(range(8))
    for t in tasks:
        source = dict(task=t,splits={})
        for split in ("train","val","test"):
            n=4
            y = np.zeros((n,100),"f4")
            x = np.zeros((n,3,20,20),"f4")
            g = np.array([f"{t}-{split}-{i}" for i in range(n)])
            p = raw/f"{t}.{split}.npz"
            np.savez(p,x=x,y=y,group=g)
            source["splits"][split] = dict(count=n,sha256=a._sha(p.read_bytes()),
                                           ranges={k:{} for k in g.tolist()})
        (raw/f"{t}.source.json").write_bytes(a._encode(source))
        for seed in seeds:
            for arm in arms:
                v = np.full((n,10,10),5.,"f4")
                v[:,2:8,2:8] = 2.
                scale = 1 if arm=="Algo" else 2
                np.savez(root/"pred"/f"{t}.{arm}.{seed}.npz",pred=v.reshape(n,100)*scale)
    return raw,root,tasks,arms,seeds


class AuditTests(unittest.TestCase):
    def setUp(self):
        t = TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.args = _fixture(Path(t.name))
        self.raw,self.root,*_ = self.args

    def test_roundtrip_and_retry(self):
        pin = a.freeze(*self.args)
        self.assertEqual(pin,a.freeze(*self.args))
        self.assertEqual(pin,a._sha((self.root/"seal.json").read_bytes()))
        result = a.score(*self.args,pin)
        self.assertEqual(result["predictions"],32)
        f = self.root/"scores"/"CFD.Algo.1.npz"
        with np.load(f) as z:
            self.assertEqual(z.files,["errors","core","group"])
            np.testing.assert_allclose(z["core"],2.)
            np.testing.assert_allclose(z["errors"],np.sqrt(17.44))
        f.unlink()
        self.assertEqual(a.score(*self.args,pin),result)
        self.assertEqual(a._sha(f.read_bytes()),result["scores"][f.name])
        self.assertEqual(a.score(*self.args,pin),result)
        self.assertTrue(report.report(self.root,"Algo",["Base"],200).is_dir())

    def test_no_label_reads_until_validated(self):
        orig = a._read
        def guard(path):
            self.assertFalse(path.name.endswith(".test.npz"))
            return orig(path)
        with patch.object(a,"_read",side_effect=guard):
            pin = a.freeze(*self.args)
            p=self.root/"pred"/"CFD.Algo.1.npz"
            np.savez(p,pred=np.zeros((4,100),"f4"))
            with self.assertRaisesRegex(ValueError,"changed after sealing"):
                a.score(*self.args,pin)
            with self.assertRaisesRegex(ValueError,"conflicting receipt"):
                a.freeze(*self.args)
            p.unlink()
            with self.assertRaisesRegex(ValueError,"incomplete"):
                a.score(*self.args,pin)
            with self.assertRaisesRegex(ValueError,"untrusted"):
                a.score(*self.args,"0"*64)

    def test_no_foreign_or_invalid_predictions(self):
        p = self.root/"pred"/"CFD.Algo.1.npz"
        for bad in (np.zeros((4,100)),np.zeros((3,100),"f4"),np.full((4,100),np.nan,"f4")):
            np.savez(p,pred=bad)
            with self.assertRaisesRegex(ValueError,"invalid forecast"):
                a.freeze(*self.args)
        np.savez(p,pred=np.zeros((4,100),"f4"),y=np.zeros((4,100)))
        with self.assertRaisesRegex(ValueError,"only pred"):
            a.freeze(*self.args)
        np.savez(self.root/"pred"/"Other.Algo.1.npz",pred=np.zeros((4,100),"f4"))
        with self.assertRaisesRegex(ValueError,"unexpected"):
            a.freeze(*self.args)
        self.assertFalse((self.root/"seal.json").exists())

    def test_changed_source_or_receipt(self):
        pin = a.freeze(*self.args)
        for name in ("CFD.test.npz","Acoustic.train.npz","CFD.source.json"):
            path = self.raw/name
            original = path.read_bytes()
            path.write_bytes(original+b" ")
            with self.assertRaisesRegex(ValueError,"changed"):
                a.score(*self.args,pin)
            path.write_bytes(original)
        self.assertFalse((self.root/"scored.json").exists())
        a.score(*self.args,pin)
        path = self.root/"scores"/"CFD.Algo.2.npz"
        with np.load(path) as f:
            fields = dict(f)
        np.savez(path, **dict(fields,core=fields["core"]+1.))
        with self.assertRaisesRegex(ValueError,"scoring receipt mismatch"):
            report.report(self.root,"Algo",["Base"],200)
        with self.assertRaisesRegex(ValueError,"changed score"):
            a.score(*self.args,pin)

    def test_interrupted_score_publication(self):
        pin = a.freeze(*self.args)
        original = a._publish
        def stop(path,data,temp):
            if len(list((self.root/"scores").glob("*.npz"))) >= 3:
                raise RuntimeError("interruption")
            return original(path,data,temp)
        with patch.object(a,"_publish",side_effect=stop):
            with self.assertRaisesRegex(RuntimeError,"interruption"):
                a.score(*self.args,pin)
        self.assertFalse((self.root/"scored.json").exists())
        self.assertEqual(a.score(*self.args,pin)["predictions"],32)

    def test_duplicate_source_ids(self):
        path = self.raw/"Acoustic.source.json"
        m = json.loads(path.read_bytes())
        m["splits"]["test"]["ranges"] = m["splits"]["val"]["ranges"]
        path.write_bytes(a._encode(m))
        with self.assertRaisesRegex(ValueError,"repeated source"):
            a.freeze(*self.args)
