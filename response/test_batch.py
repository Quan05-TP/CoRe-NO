"""Synthetic fixtures only. No evaluation split is required."""
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from atlas.episodes import Cases, Stream, reveal
from .batch import _nested, pack_frozen, train_batch, validation_batches


def _example(i, k=16, t=32, c=2):
    x = np.zeros((1+i%3, 8), "f")
    x[:, 2] = i
    return dict(x=x, q=np.array([[.2,.3],[.7,.8]], "f"),
                w=np.array([1., 2.]), group=f"group-{i//2}", entity=f"case-{i}",
                y=np.full((2,c), i, "f"), y8=np.full((2,c), 5000.),
                sx=np.stack([np.linspace(0,1,k),np.zeros(k)], axis=1),
                sy=np.full((k,t), 2*i, "f"))


class ResponseBatchTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        tasks = dict(CY=(16,32,2), AR=(32,1,4), HX=(0,1,4), LDC=(0,1,3), Lake=(0,1,1))
        for task,args in tasks.items():
            for part,start,n in [("train",0,60),("val",100,11)]:
                folder = cls.root/task/part
                folder.mkdir(parents=True)
                for i in range(start,start+n):
                    np.savez(folder/f"{i:04d}.npz", **_example(i,*args))
        cls.stream = Stream(cls.root, ["CY"], "cpu")
        cls.row = dict(domains=["CY"],track="transfer",seed=13)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_disjoint_support_and_exposure(self):
        b,y,sy,mask,added = train_batch(self.stream,self.row,10)
        sb,ty,ss = b["support"]
        groups = (b["x"][:,0,2].long()//2).tolist()
        sg = (sb["x"][:,0,2].long()//2).tolist()
        self.assertEqual(len(set(sg)),16)
        self.assertFalse(set(groups) & set(sg))
        self.assertTrue(sb["mask"].all())
        self.assertTrue(torch.equal(ss,sb["sy"]))
        self.assertTrue(torch.allclose(ty[:,:,0].mean(), torch.tensor(0.), atol=1e-6))
        self.assertEqual(len(y),8)
        self.assertNotIn("sy",b)
        self.assertNotIn("y",b)
        self.assertNotIn("y8",b)
        self.assertNotIn("y8",sb)
        self.assertFalse((mask & added).any())
        self.assertTrue((added.sum(1)==1).all())
        self.assertFalse(reveal(b,sy,mask)["sy"][~mask].any())
        b2,y2,s2,m2,a2 = train_batch(self.stream,dict(self.row,model="other"),10)
        for u,v in [(b["x"],b2["x"]),(mask,m2),(added,a2),(y,y2),(sy,s2)]:
            self.assertTrue(torch.equal(u,v))
        b3,_,_,m3,a3 = train_batch(self.stream,dict(self.row,support_count=0),10)
        self.assertTrue(torch.equal(b["x"],b3["x"]))
        self.assertTrue(torch.equal(mask,m3) and torch.equal(added,a3))

    def test_query_labels_and_withheld_sensor_values_cannot_change_inputs(self):
        src = self.stream.train["CY"]
        query = _example(100)
        b,y,sy = pack_frozen([query],"CY",src,"cpu",self.row)
        query["y"] += 10000
        query["sy"] += 9000
        z,ty,ss = pack_frozen([query],"CY",src,"cpu",self.row,stats="ignored")
        self.assertFalse(torch.equal(y,ty) or torch.equal(sy,ss))
        for key in b.keys()-{"support"}:
            if key=="reading_width":
                self.assertEqual(b[key],z[key])
            else:
                self.assertTrue(torch.equal(b[key],z[key]),key)
        for u,v in zip(b["support"][1:],z["support"][1:]):
            self.assertTrue(torch.equal(u,v))
        self.assertAlmostEqual(float(b["ymean"][0,0]),float(b["support"][0]["x"][:,0,2].mean()))

    def test_zero_support_does_not_touch_train(self):
        row = dict(self.row,support_count=0)
        b,_,_ = pack_frozen([_example(100,32,1,4)],"AR",None,"cpu",row)
        self.assertNotIn("support",b)
        self.assertFalse(b["ctx"].any())
        self.assertTrue(torch.allclose(b["ystd"][0],torch.tensor([50.,50.,2500.,.01])))

    def test_validation_and_non_transfer(self):
        tasks = ["HX","LDC","Lake","AR","CY"]
        streams = Stream(self.root,tasks,"cpu")
        row = dict(self.row,domains=tasks,track="joint",batch_size=3,val_cases=7)
        batches = list(validation_batches(streams,row))
        self.assertEqual([t for t,*_ in batches],[t for t in tasks for _ in range(3)])
        for t,b,y,sy in batches:
            self.assertNotIn("support",b)
            self.assertFalse(b["ctx"].any())
            self.assertEqual(float(b["ymean"][0,0]),29.5)
            self.assertLessEqual(len(y),3)
            self.assertTrue((b["x"][:,0,2]>=100).all())
        for t,b,y,sy in validation_batches(streams,dict(row,track="transfer")):
            sb,_,_ = b["support"]
            self.assertEqual(len(sb["x"]),16)
            self.assertTrue((sb["x"][:,0,2]<60).all())
            self.assertEqual(sb["sx"].size(1),sy.size(1))
        single = Stream(self.root,["HX"],"cpu")
        b,_,_,m,a = train_batch(single,dict(row,domains=["HX"],track="single"),1)
        self.assertEqual(tuple(m.shape),(3,0))
        self.assertEqual(tuple(a.shape),(3,0))

    def test_budget_endpoints_and_nested_increment(self):
        for k in (0,1,16,32):
            m,a = _nested(torch.zeros(1024,k,32),np.random.default_rng(33))
            self.assertFalse((m&a).any())
            self.assertEqual(int(m.sum(1).min()),0)
            self.assertEqual(int((m|a).sum(1).max()),k)
            if k:
                self.assertTrue((a.sum(1)==1).all())
            if k>=16:
                self.assertIn(16,(m|a).sum(1).tolist())

    def test_wrong_support_rejected(self):
        for source in (Cases(self.root,"CY","val"),Cases(self.root,"HX","train"),[_example(1)]):
            with self.assertRaises(ValueError):
                pack_frozen([_example(0)],"CY",source,"cpu",self.row)
        with self.assertRaises(ValueError):
            train_batch(self.stream,dict(self.row,domains=["AR"]),0)


if __name__=="__main__":
    unittest.main()
