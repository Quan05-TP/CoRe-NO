"""Synthetic fixtures only. No experiment archive or real test folder required."""
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch

from . import data, synthetic


def row(group,channels=1,n=6,m=5,offset=0.):
    rng = np.random.default_rng(32+n+m)
    return dict(x=rng.random((n,8),dtype=np.float32),
                q=rng.uniform(.01,.2,size=(m,2)).astype('f4'),
                y=(rng.normal(size=(m,channels))+offset).astype('f4'),
                group=group,w=np.arange(1,m+1,dtype='f4'),
                # Object fields fail to decode under allow_pickle=False.
                sx=np.array([None],object),sy=np.array([None],object),
                y8=np.array([None],object))


def put(root,task,split,i,record):
    path = root/task/split/f'{i:05d}.npz'
    path.parent.mkdir(exist_ok=True,parents=True)
    np.savez(path,**record)
    return path


class DataPanel(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_atlas_no_unobserved_fields_or_test_paths(self):
        for task,c in dict(AR=4,CY=2,LDC=3,HX=4,EL=2,PO=1,Lake=1,Darcy=3,Transport=1).items():
            with self.subTest(task=task):
                for split in ('train','val'):
                    for i in range(2):
                        put(self.root,task,split,i,row(split+str(i),c,n=3+i,m=4+i))
                with patch.object(data.np,'load',wraps=np.load) as load:
                    train,val,meta = data.get_data(self.root,task,'cpu',13,validation='outer')
                self.assertEqual({call.args[0].parent.name for call in load.call_args_list},
                                 {'train','val'})
                json.dumps(meta,allow_nan=False)
                self.assertEqual(meta['channels'],c)
                for b in (train,val):
                    self.assertEqual(set(b),set('x xm q w sx sy mask ctx cm tm ymean ystd smean sstd y'.split()))
                    self.assertTrue(all(torch.is_tensor(v) for v in b.values()))
                    self.assertEqual(b['y'].shape,(2,5,4))
                    self.assertEqual(b['x'].shape,(2,4,8))
                    self.assertEqual(b['xm'].sum().item(),7)
                    self.assertEqual(b['cm'].sum().item(),2*c)
                    self.assertFalse(b['x'][~b['xm']].any())
                    self.assertFalse(b['y'][b['w']==0].any())
                    self.assertFalse(b['y'][...,c:].any())
                    torch.testing.assert_close(b['w'].sum(1),torch.ones(2))
                    for k in ('sx','sy','mask'):
                        self.assertEqual(b[k].numel(),0)
                    for k in ('ctx','tm','smean'):
                        self.assertFalse(b[k].any())
                    self.assertTrue((b['sstd']==1).all())

    def test_independent_groups_models_and_train_only_scales(self):
        for i,key in enumerate(['a','b','a','c','d','b','overlap']):
            put(self.root,'CY','train',i,row(key,2,offset=i))
        for i,key in enumerate(['v','v','overlap']):
            put(self.root,'CY','val',i,row(key,2,offset=1000))
        a,b,meta = data.get_data(self.root,'CY','cpu',13)
        x,y,other = data.get_data(self.root,'CY','cpu',101)
        self.assertEqual(meta,other)
        self.assertEqual(meta['train_count'],4)
        self.assertEqual(meta['val_count'],2)
        self.assertEqual(meta['group_overlap'],0)
        self.assertTrue((b['ymean']<10).all())
        self.assertGreater(b['y'][...,:2].mean().item(),20)
        for k in a:
            self.assertTrue(torch.equal(a[k],x[k]))
            self.assertTrue(torch.equal(b[k],y[k]))
        for i,key in enumerate(['v','v','overlap']):
            put(self.root,'CY','val',i,row(key,2,offset=-1e4))
        a2,b2,m2 = data.get_data(self.root,'CY','cpu',47)
        self.assertEqual(meta['train_sha256'],m2['train_sha256'])
        self.assertEqual(meta['val_inputs_sha256'],m2['val_inputs_sha256'])
        self.assertNotEqual(meta['val_labels_sha256'],m2['val_labels_sha256'])
        for k in a:
            self.assertTrue(torch.equal(a[k],a2[k]))
            if k!='y':
                self.assertTrue(torch.equal(b[k],b2[k]))

    def test_dense_primary_and_explicit_outer(self):
        for task,(name,n) in data.CENTERS.items():
            with self.subTest(task=task):
                c = 4 if task=='HX' else 3
                put(self.root,task,'train',0,row('train',c))
                rng = np.random.default_rng(520)
                groups = np.array(['g0','g1','g2','g3'])
                x = rng.random((len(groups),7,5),dtype=np.float32)
                q = rng.uniform(.4,.6,size=(n+1,2)).astype('f4')
                q[-1] = .0
                y = rng.normal(size=(len(groups),n+1,c)).astype('f4')
                for i,g in enumerate(groups):
                    r = row(g,c)
                    r['x'] = np.pad(x[i],((0,0),(0,3)))
                    put(self.root,task,'val',i,r)
                center = self.root/'dense'/name
                center.mkdir(parents=True)
                np.savez(center/'val.npz',x=x,q=q,y=y,group=groups)
                with patch.dict(os.environ,{'NEXTOP_CENTER_ROOT':str(center.parent)}):
                    train,val,meta = data.get_data(self.root,task,'cpu',13,val_count=2)
                    self.assertEqual(meta['validation'],'center')
                    self.assertEqual(val['q'].shape,(2,n,2))
                    ids = sorted(range(len(groups)),key=lambda i:hashlib.sha256(
                        ('dense_v1|'+str(groups[i])).encode()).digest())[:2]
                    np.testing.assert_array_equal(x[ids],val['x'][...,:5].numpy())
                    undo = val['y']*val['ystd'][:,None]+val['ymean'][:,None]
                    np.testing.assert_allclose(undo[...,:c].numpy(),y[ids,:n],atol=1e-6)
                    train2,val2,meta2 = data.get_data(self.root,task,'cpu',13,validation='outer')
                    self.assertEqual(meta2['validation'],'outer')
                    self.assertEqual(val2['q'].shape,(4,5,2))
                    self.assertTrue(torch.equal(train['y'],train2['y']))
                    np.savez(center/'val.npz',x=x,q=q,y=y,group=groups[::-1])
                    with self.assertRaisesRegex(ValueError,'disagree'):
                        data.get_data(self.root,task,'cpu',13,validation='center')

    def test_geometry_only_coverage_and_quadrature(self):
        r = row('group',n=400,m=380)
        a = data._row(r)
        b = data._row(dict(r,y=-r['y'],x=np.column_stack((r['x'][:,:2],-r['x'][:,2:]))))
        self.assertEqual(a['q'].shape,(256,2))
        self.assertEqual(a['x'].shape,(256,8))
        np.testing.assert_array_equal(a['x'][:,:2],b['x'][:,:2])
        np.testing.assert_array_equal(a['q'],b['q'])
        np.testing.assert_array_equal(a['w'],b['w'])
        np.testing.assert_array_equal(a['y'],-b['y'])
        self.assertEqual(a['w'].sum(),r['w'].sum())

    def test_synthetic_separate_api(self):
        # Never request true holdout simulations. The artificial generator
        # catches accidental requests from the train/val code path.
        def fake(task,part,seed,count):
            n = synthetic.LENGTHS[part]
            for i in range(count):
                yield row(f'{task}-{part}-{seed}-{i}',n=128,m=n,offset=100 if part=='test' else 0.)
        for task in synthetic.TASKS:
            with self.subTest(task=task),patch.object(synthetic,'generate',side_effect=fake) as gen:
                train,val,meta = data.get_data(None,task,'cpu',47,train_count=3,val_count=2)
                self.assertEqual([c.args for c in gen.call_args_list],
                                 [(task,'train',20261218,3),(task,'val',20261218,2)])
                self.assertEqual(val['q'].shape,(2,256,2))
                self.assertEqual(meta['train_q_range'],[192,192])
                test,info = data.get_synthetic_test(task,'cpu',train,seed=42,count=4)
                self.assertEqual(test['q'].shape,(4,484,2))
                self.assertEqual(info['regimes'],list(synthetic.REGIMES))
                self.assertTrue(torch.equal(train['ystd'][0],test['ystd'][0]))
                self.assertTrue(torch.equal(train['ymean'][0],test['ymean'][0]))
                with self.assertRaisesRegex(ValueError,'synthetic holdout only'):
                    data.get_synthetic_test('HX','cpu',train)

    def test_fail_closed(self):
        put(self.root,'PO','train',0,row('shared'))
        put(self.root,'PO','val',0,row('shared'))
        with self.assertRaisesRegex(ValueError,'independent'):
            data.get_data(self.root,'PO','cpu',13)
        with self.assertRaisesRegex(ValueError,'unknown task'):
            data.get_data(self.root,'../test','cpu',13)
        with self.assertRaisesRegex(ValueError,'Atlas panel'):
            data._atlas(self.root,'PO','test',10)
        with self.assertRaises(ValueError):
            data.get_data(self.root,'PO','cpu',13,train_count=0)
        with patch.dict(os.environ,{'NEXTOP_CENTER_ROOT':str(self.root)}):
            with self.assertRaises(FileNotFoundError):
                data.get_data(self.root,'HX','cpu',13,validation='center')
