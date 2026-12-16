"""In-memory models and tiny synthetic data only, never benchmark files."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from . import score as scoring


class Probe(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("level", torch.tensor(0.))
        self.calls = []

    def forward(self, b):
        if self.training or "y" in b or "y8" in b or b["sy"][~b["mask"]].count_nonzero():
            raise AssertionError("unmasked readings or evaluation labels")
        context = len(b["support"][1]) if "support" in b else 0
        self.calls.append((context,b["sy"].clone(),b["mask"].clone(),b["q"].size(1)))
        # Predict a constant zero in physical units irrespective of context.
        value = (self.level-b["ymean"])/b["ystd"].clamp_min(1.e-7)
        return {"mean":value[:,None].expand(-1,b["q"].size(1),-1)}


def _fixtures(root,task,k,n):
    for split,count in [("train",n),("val",1),("test",3)]:
        d = root/task/split
        d.mkdir(parents=True)
        for i in range(count):
            group = f"{split}-{i//2 if split=='test' else i}"
            y = np.array([0., 2.]) if split!="test" else np.array([0.,0.,2.+2.*i])
            q = np.column_stack([np.linspace(0.,1.,len(y)),np.zeros(len(y))])
            np.savez(d/f"{i:04d}.npz",x=np.zeros((2,8),"f"),q=q,
                     y=y[:,None],w=np.r_[np.ones(len(y)-1),2.],group=group,
                     y8=np.full_like(y,500.),sx=np.ones((k,2)),
                     sy=np.arange(k,dtype="f")[:,None]+i)


class ScoreTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out = self.root/"experiment"
        self.row = dict(id="tiny.13",model="Response",task="HX",domains=["HX"],targets=["HX"],
                        seed=13,track="single",config="B")
        self.probe = Probe()
        for d in ["done","weights"]:
            (self.out/d).mkdir(parents=True)
        self.weight = self.out/"weights/tiny.13.pt"
        self.receipt = self.out/"done/tiny.13.json"
        self.path = self.out/"scored/tiny.13.json"
        _fixtures(self.root,"HX",0,2)

    def freeze(self):
        torch.save(self.probe.state_dict(),self.weight)
        sha = hashlib.sha256(self.weight.read_bytes()).hexdigest()
        spec = hashlib.sha256(json.dumps(self.row,sort_keys=True,allow_nan=False).encode()).hexdigest()
        key = self.row["id"]
        self.receipt.write_text(json.dumps(dict(id=key,key=key,spec_sha256=spec,sha256=sha)))
        (self.out/"freeze.json").write_text(json.dumps(dict(weights={key:sha})))

    def run_score(self):
        with patch("response.fit.build_model",return_value=self.probe):
            return scoring.score(self.row,self.root,self.out,"cpu")

    def test_closed_before_freeze_and_on_bad_proof(self):
        with patch.object(scoring,"_load",side_effect=AssertionError("early data access")):
            with self.assertRaises(FileNotFoundError):
                self.run_score()
            self.freeze()
            self.row["seed"] += 1
            with self.assertRaisesRegex(ValueError,"receipt"):
                self.run_score()
            self.row["seed"] -= 1
            self.weight.write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError,"weights"):
                self.run_score()
            self.freeze()
            (self.out/"freeze.json").write_text(json.dumps(dict(weights={"tiny.13":"0"*64})))
            with self.assertRaisesRegex(ValueError,"receipt"):
                self.run_score()
        self.assertFalse(self.path.exists())

    def test_weighted_full_field_groups_and_resume(self):
        self.freeze()
        with patch.object(scoring,"TILE",2):
            result = self.run_score()
        self.assertEqual(result,json.loads(self.path.read_text()))
        self.assertEqual([r[-1] for r in self.probe.calls],[2,1])
        panel, = result["panels"]
        self.assertEqual((panel["view"],panel["n_groups"],panel["n_objects"]),("K0",2,3))
        self.assertEqual([g["points"] for g in panel["groups"]],[6,3])
        # First group mean = (2+4)/2/sqrt(2), second = 6/sqrt(2).
        self.assertAlmostEqual(panel["rmse"],4.5/np.sqrt(2),places=6)
        self.assertAlmostEqual(panel["physical_rmse"][0],4.5/np.sqrt(2),places=6)
        self.assertEqual(self.run_score(),result)
        self.assertEqual(len(self.probe.calls),2)
        self.weight.write_bytes(b"corrupt")
        with self.assertRaisesRegex(ValueError,"weights"):
            self.run_score()

    def test_transfer_reference_and_shuffle(self):
        _fixtures(self.root,"AR_like",32,64)
        self.row.update(targets=["AR_like"],track="transfer")
        self.freeze()
        result = self.run_score()
        self.assertEqual(len(result["panels"]),9)
        for p in result["panels"]:
            self.assertAlmostEqual(p["rmse"],4.5/np.sqrt(2),places=6)
        self.assertEqual({c[0] for c in self.probe.calls},{0,16,64})
        for i in range(0,9,3):
            empty,normal,rotated = self.probe.calls[i:i+3]
            self.assertFalse(empty[1].any())
            self.assertTrue((normal[2].sum(1)==16).all())
            self.assertTrue(torch.equal(normal[2],rotated[2]))
            self.assertTrue(torch.equal(normal[1][:,::2].roll(1,1),rotated[1][:,::2]))
            self.assertFalse(torch.equal(normal[1],rotated[1]))

    def test_nonfinite_scores_never_published(self):
        self.probe.level.fill_(float("nan"))
        self.freeze()
        with self.assertRaises(FloatingPointError):
            self.run_score()
        self.assertFalse(self.path.exists())

    def test_strict_source_isolation(self):
        self.row.update(track="transfer")
        self.freeze()
        with self.assertRaisesRegex(ValueError,"training domain"):
            self.run_score()
        self.assertFalse(self.path.exists())


if __name__=="__main__":
    unittest.main()
