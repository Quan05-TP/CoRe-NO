"""Synthetic-only regression checks, including exact interruption recovery."""
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from engine import fit,load,dump
from episodes import View, support,digest
from other_data import publish,save_split
from network import ResponseOperator
from schedule import design,budget
from run import inspect_data,dispatch,one


class Runtime(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        rng=np.random.default_rng(123)
        def fake(folder):
            info={}
            for name in ['train','val','test']:
                info[name]=save_split(folder,name,rng.random((8,12,3)),rng.random((42,2)),
                        rng.random((8,42,3)),[name+str(i) for i in range(8)])
            return dict(diagnostic=True,splits=info)
        publish(self.root,'LDC',fake)

    def test_checkpoint_restart(self):
        row=next(r for r in design() if r['method']=='P' and r['task']=='LDC')
        a=SimpleNamespace(data=self.root,batch=3,queries=8,support=2,support_points=4,steps=4,
                validate=2,width=16,lr=.001,val_cases=3,bf16=False,chunk=32)
        d=torch.device('cpu')
        from engine import batch
        calls=0
        def interruption(*args):
            nonlocal calls
            calls+=1
            if calls==3:raise RuntimeError('planned stop')
            return batch(*args)
        # The fit path must not require a target test file.
        (self.root/'LDC/test.npz').rename(self.root/'hidden.npz')
        with patch('engine.batch',interruption), self.assertRaisesRegex(RuntimeError,'planned stop'):
            fit(row,self.root/'split',a,d)
        resumed=fit(row,self.root/'split',a,d)
        reference=fit(row,self.root/'full',a,d)
        self.assertEqual(reference['history'],resumed['history'])
        for k,v in torch.load(self.root/'split/best.pt',weights_only=True).items():
            self.assertTrue(torch.equal(v,torch.load(self.root/'full/best.pt',weights_only=True)[k]))

    def test_scope_and_corruption(self):
        with self.assertRaises(ValueError):
            inspect_data(self.root,'LDC',False,False)
        inspect_data(self.root,'LDC',True,False)
        with (self.root/'LDC/train.npz').open('ab') as f:f.write(b'changed')
        with self.assertRaisesRegex(ValueError,'digest'):
            inspect_data(self.root,'LDC',True,True)

    def test_partition(self):
        plan=design()
        self.assertEqual(len(plan),423)
        self.assertEqual(budget(plan)['stages']['stage1']['fits'],171)
        self.assertEqual(len({r['run'] for r in plan}),len(plan))
        v=View(self.root,'LDC','train')
        ctx=support(v,np.random.default_rng(9),4,3,'cpu',2,v.groups[:2])
        for i in range(2):
            arr=ctx['x'][i]
            self.assertEqual(len(arr.unique(dim=0)),4)
            self.assertFalse((arr==torch.from_numpy(v.observations([i]))).all(dim=-1).all(dim=-1).any())

    def test_invariance(self):
        x=torch.rand(3,8,9)
        x[:,:,7]=0
        x[:,2:4,7]=1
        net=ResponseOperator(9,4,32,task='AR').eval()
        q=torch.rand(3,7,2)
        with torch.no_grad():
            m=net(x,q)
            x[:,4:,8]+=100
            torch.testing.assert_close(net(x,q),m)
            torch.testing.assert_close(m,torch.cat([net(x,q[:,:3]),net(x,q[:,3:])],1))
            x[:,2,8]+=1
            self.assertFalse(torch.equal(net(x,q),m))

    def test_cpu_lane_and_stale_scores(self):
        # A CPU-only group in a GPU job must never create a CUDA worker.
        row=next(r for r in design() if r['method']=='XGB')
        args=SimpleNamespace(out=self.root,no_tune=False)
        dest=self.root/row['run']
        dest.mkdir()
        (dest/'best.ubj').write_bytes(b'test')
        dump(dest/'fit.json',dict(checkpoint='best.ubj',sha256=digest(dest/'best.ubj')))
        dispatch(args,[row],'fit',['cuda:0'],float('inf'))
        dump(dest/'scores.json',dict(checkpoint_sha256='incorrect'))
        with self.assertRaisesRegex(ValueError,'tree score mismatch'):
            one(row,args,torch.device('cpu'),'score')


if __name__=='__main__':unittest.main()
