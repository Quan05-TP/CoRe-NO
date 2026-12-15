"""Invariants of frozen scoring, using no real test split."""
import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from .evaluate import evaluate


class _Inspector(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.appeared = []

    def forward(self, b):
        if "y" in b or "y8" in b or b["sy"][~b["mask"]].count_nonzero():
            raise AssertionError("hidden evidence sent to prediction")
        self.appeared.append((float(b["ctx"].abs().sum()), float(b["ymean"][0,0])))
        shape = (*b["q"].shape[:2],4)
        # Predict zero in normalized units. Prefer descending sensor indices.
        return {"mean":torch.zeros(shape),"var":torch.ones(shape),
                "gain": torch.arange(b["sx"].shape[1]).float().expand(shape[0],-1)}


def _fixture(root, task, k):
    for part, count in [("train",64),("val",2),("test",2)]:
        p = root/task/part
        p.mkdir(parents=True)
        for i in range(count):
            y = np.array([[1.],[3.]]) if part=="train" else np.full((2,1), 2+2*i)
            np.savez(p/f"{i:02d}.npz", y=y, q=np.array([[.3,.1],[.7,.9]]), w=np.array([1.,3.]),
                     group=f"{part}_{i}",x=np.ones((1,8))*.5,
                     sx=np.column_stack([np.linspace(0,1,k),np.zeros(k)]),
                     sy=np.ones((k,1))*(i+1))


class FrozenScoring(unittest.TestCase):
    def test_heldout_uses_only_own_support(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            _fixture(p,"PO",0)
            model = _Inspector()
            row = dict(task="elliptic", track="heldout", model="TNP")
            evaluate(model,row,p,p/"out.csv","cpu")
            self.assertEqual(model.appeared[0],(0.,0.))
            self.assertEqual([m[1] for m in model.appeared[1:]], [2.,2.])
            with (p/"out.csv").open() as f:
                scores = list(csv.DictReader(f))
            self.assertEqual([s["context"] for s in scores], ["0","0","16","16","64","64"])
            self.assertEqual([float(s["rmse"]) for s in scores],[2.,4.,0.,2.,0.,2.])

    def test_acquisition_reveals_only_selected(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            _fixture(p,"CY",16)
            row = dict(task="CY", track="single", model="TNP")
            evaluate(_Inspector(),row,p,p/"out.csv","cpu")
            with (p/"out.csv").open() as f:
                scores = list(csv.DictReader(f))
            active = [s for s in scores if s["view"]=="active4"]
            self.assertEqual(len(active),2)
            self.assertEqual({s["sites"] for s in active},{"12|13|14|15"})
            self.assertEqual({float(s["gain_observed"]) for s in active}, {0.})
