"""Synthetic pre-seal integrity checks, including a forbidden test array."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from . import panel, verify as v


def _write(path, obj):
    path.write_text(json.dumps(obj,sort_keys=True),encoding="utf8")


def _fixture(tmp):
    raw, public, root = (tmp/k for k in ("raw","public","root"))
    raw.mkdir()
    root.mkdir()
    for task in v.TASKS:
        source = dict(task=task,splits={})
        family = "RB" if task=="RBv" else task
        for split,n in (("train",4),("val",2),("test",3)):
            path = raw/f"{task}.{split}.npz"
            ids = [f"{family}-{split}-{i}" for i in range(n)]
            x = np.full((n,3,20,20),v.TASKS.index(family),"f4")
            x[:,0,0,0] = np.arange(n)
            x[:,:,5:15,5:15] = 0.
            # np.load(...,allow_pickle=False) raises on any test y access.
            y = np.array([None],object) if split=="test" else np.zeros((n,100),"f4")
            np.savez(path,x=x,y=y,group=ids)
            source["splits"][split] = dict(count=n,sha256=v._sha(path),ranges=dict.fromkeys(ids))
        _write(raw/f"{task}.source.json",source)
    panel.export(raw,public,v.TASKS)
    _write(root/"neural.json",dict(batch=13,steps=77))
    for layout in panel.LAYOUTS:
        folder = root/layout
        for sub in ("pred","timing"):
            (folder/sub).mkdir(parents=True)
        for task in v.TASKS:
            src = {"RBv"} if task=="RBv" else set(panel.FAMILIES)-{task}
            files = [public/f"{t}.{s}.npz" for t in src for s in ("train","val")]
            files.append(public/f"{task}.test.npz")
            inputs = {p.name:v._sha(p) for p in files}
            _write(root/f"neural.{task}.inputs.json",inputs)
            for arm in ("MLP","AKR"):
                key = f"{task}.{arm}.0"
                file = folder/"pred"/(key+".npz")
                np.savez(file,pred=np.ones((3,100),"f4"))
                row = dict(task=task,arm=arm,seed=0,layout=layout,inputs=inputs,
                           prediction_sha256=v._sha(file))
                if arm=="MLP":
                    row.update(steps=77,batch=13,train=4*len(src),val=2*len(src),test=3)
                _write(folder/"timing"/(key+".json"),row)
    return raw,public,root


class VerifyTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.args = _fixture(self.base)
        self.raw,self.public,self.root = self.args

    def test_readonly_and_no_test_y_access(self):
        def snapshot():
            return {p:(p.stat().st_mtime_ns,p.stat().st_size) for p in self.base.rglob("*")}
        before = snapshot()
        self.assertEqual(v.verify(*self.args)["predictions"],24)
        self.assertEqual(before,snapshot())
        with self.assertRaisesRegex(ValueError,"matrix"):
            v.verify(*self.args,seeds=[0,1])

    def test_public_values_and_label_separation_even_if_repinned(self):
        for name,change,reason in (("CFD.test.npz","reverse","row order"),
                                   ("RBv.test.npz","leak","public fields"),
                                   ("Acoustic.val.npz","y","changed y"),
                                   ("RB.train.npz","y","changed y")):
            with self.subTest(file=name):
                file = self.public/name
                old = file.read_bytes()
                manifest = self.public/"manifest.json"
                pins = v._json(manifest)
                with np.load(file,allow_pickle=False) as d:
                    arrays = {k:d[k] for k in d.files}
                if change=="reverse":
                    arrays["x"] = arrays["x"][::-1]
                else:
                    arrays["y"] = np.ones((len(arrays["x"]),100),"f4")
                np.savez(file,**arrays)
                pins[name][1] = v._sha(file)
                _write(manifest,pins)
                with self.assertRaisesRegex(ValueError,reason):
                    v.verify(*self.args)
                file.write_bytes(old)
                pins[name][1] = v._sha(file)
                _write(manifest,pins)

    def test_raw_archive_sha(self):
        with (self.raw/"CFD.test.npz").open("ab") as f:
            f.write(b"tamper")
        with self.assertRaisesRegex(ValueError,"archive digest"):
            v.verify(*self.args)

    def test_timing_hash_inputs_and_configuration(self):
        for key,change,why in (("CFD.AKR.0","prediction_sha256","prediction digest"),
                               ("Acoustic.MLP.0","inputs","invalid inputs"),
                               ("RBv.MLP.0","inputs","invalid inputs"),
                               ("RB.MLP.0","steps","neural configuration"),
                               ("RB.MLP.0","layout","timing identity")):
            with self.subTest(key=key,field=change):
                path = self.root/"one"/"timing"/(key+".json")
                old = path.read_bytes()
                row = v._json(path)
                if change=="inputs":
                    extra = "RB.train.npz" if key.startswith("RBv") else "Acoustic.val.npz"
                    row["inputs"][extra] = v._sha(self.public/extra)
                else:
                    row[change] = "wrong"
                _write(path,row)
                with self.assertRaisesRegex(ValueError,why):
                    v.verify(*self.args)
                path.write_bytes(old)

    def test_missing_pair_and_unmatched_files(self):
        (self.root/"small/timing/CFD.MLP.0.json").unlink()
        with self.assertRaisesRegex(ValueError,"unmatched"):
            v.verify(*self.args)
        (self.root/"small/pred/CFD.MLP.0.npz").unlink()
        with self.assertRaisesRegex(ValueError,"matrix"):
            v.verify(*self.args)


if __name__=="__main__":
    unittest.main()
