"""Synthetic compatibility tests. Optional single-thread cost check:

    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -B -m nextop.test_mesh
"""
from __future__ import annotations

from time import perf_counter
import tracemalloc
import unittest
from unittest.mock import patch

import numpy as np
import torch
from atlas import episodes
from fieldcv import geometry_response as op, geometry_response_run as prior
from fieldcv.test_geometry_response import synthetic

from . import mesh


def _rows(batch):
    return [{k:v[i] for k,v in batch.items()} for i in range(len(batch['x']))]


def _batches(s,z):
    train = _rows(s)
    stats = episodes.scales(train)
    b,y,sy = episodes.pack(train,stats,episodes.support([]),'cpu')
    a = dict(b,y=y,sy=sy,mask=episodes.uniform(sy))
    query = [dict(r,y=np.zeros((len(r['q']),len(stats[0])))) for r in _rows(z)]
    b,_,sy = episodes.pack(query,stats,episodes.support([]),'cpu')
    return a,dict(b,sy=sy,mask=episodes.uniform(sy)),stats


def _toy(shape='gap'):
    s,z = synthetic(shape)
    return dict(s,y=s['y'][...,:4]),z


def _pad(batch):
    pad = torch.nn.functional.pad
    out = dict(batch)
    for k in ('x','q','y'):
        if k in batch:
            out[k] = pad(batch[k],(0,0,0,3),value=999.)
    for k in ('xm','w'):
        out[k] = pad(batch[k],(0,3))
    return out


class TestMesh(unittest.TestCase):
    def test_reference_agreement_smooth_and_gap(self):
        for shape in ('gap','smooth'):
            s,z = _toy(shape)
            train,public,stats = _batches(s,z)
            self.assertTrue(mesh.applicable(train))
            for mode in mesh.MODES:
                with self.subTest(shape=shape,mode=mode):
                    model = mesh.Mesh(train,mode)
                    self.assertEqual(list(model.parameters()),[])
                    pred = model(public).numpy()
                    if mode=='geometry':
                        ref = op.predict(s,z)
                    else:
                        ref,diag = prior.same_prior(s,z,linear=mode=='linear')
                        np.testing.assert_array_equal(model.ridge.numpy(),diag['ridge'])
                    c = len(stats[0])
                    self.assertEqual(pred.shape,(*ref.shape[:2],4))
                    self.assertFalse(pred[...,c:].any())
                    np.testing.assert_allclose(pred[...,:c],(ref-stats[0])/stats[1],
                                               atol=1.e-5,rtol=2.e-6)

    def test_padding_and_zero_boundary(self):
        s,z = _toy()
        s['y'][:,0,0] = 0.
        train,public,_ = _batches(s,z)
        compact = mesh.Mesh(train)
        self.assertEqual((~compact.active[:,0]).sum().item(),1)
        padded = mesh.Mesh(_pad(train))
        result = padded(_pad(public))
        torch.testing.assert_close(result[:,:-3],compact(public))
        self.assertFalse(result[:,-3:].any())
        self.assertFalse(result[...,3].any())
        self.assertTrue(torch.isfinite(result).all())

    def test_dispatch_is_label_blind_and_prevents_leakage(self):
        s,z = _toy()
        train,public,_ = _batches(s,z)
        self.assertTrue(mesh.applicable({k:v for k,v in train.items() if k!='y'}))
        model = mesh.Mesh(train)
        for key in ['y','ay','extra']:
            with self.assertRaisesRegex(ValueError,'without target labels'):
                model(dict(public,**{key:None}))
        for key in ['sx','sy','mask']:
            bad = {key:torch.ones((1,1))}
            self.assertFalse(mesh.applicable(dict(train,**bad)))
            with self.assertRaises(ValueError):
                model(dict(public,**bad))
        for key,i,j in [('x',3,0),('x',3,1),('q',3,0)]:
            altered = train[key].clone()
            altered[0,i,j] = -100.
            self.assertFalse(mesh.applicable(dict(train,**{key:altered})))
        self.assertFalse(mesh.applicable({k:v[:3] for k,v in train.items()}))
        q = public['q'].clone()
        q[1,0,0] += .1
        with self.assertRaisesRegex(ValueError,'shared query'):
            model(dict(public,q=q))

    def test_fit_and_cloud_cached_permutation_and_restore(self):
        s,z = _toy()
        train,public,_ = _batches(s,z)
        with patch.object(mesh,'_fit',wraps=mesh._fit) as fit, \
             patch.object(mesh,'_spatial',wraps=mesh._spatial) as mapping:
            model = mesh.Mesh(train,'dual')
            out = model(public)
            for start in (0,2):
                view = {k:v[start:start+2] for k,v in public.items()}
                torch.testing.assert_close(model(view),out[start:start+2])
            self.assertEqual(fit.call_count,1)
            self.assertEqual(mapping.call_count,1)
            view = dict(public,q=public['q'].flip(1),w=public['w'].flip(1))
            torch.testing.assert_close(model(view),out.flip(1))
            self.assertEqual(mapping.call_count,2)
        restored = mesh.Mesh(dict(train,y=train['y']*.5),'dual')
        restored(public)
        restored.load_state_dict(model.state_dict(),strict=True)
        torch.testing.assert_close(restored(public),out)

    @unittest.skipUnless(torch.cuda.is_available(),'CUDA not available')
    def test_cuda_round_trip(self):
        train,public,_ = _batches(*_toy())
        cpu = mesh.Mesh(train)(public)
        model = mesh.Mesh({k:v.cuda() for k,v in train.items()}).cuda()
        value = model({k:v.cuda() for k,v in public.items()})
        self.assertTrue(value.is_cuda)
        torch.testing.assert_close(cpu,value.cpu())


def _cost_panel(n):
    """A shared 42-site support and 841 query nodes; synthetic smooth fields."""
    rng = np.random.default_rng(13)
    q = rng.uniform(.02,.98,size=(42,2))
    t = np.linspace(0.,1.,100)
    x = np.zeros((n+96,len(t),8),'f4')
    x[:,:,0] = t
    x[:,:,2] = rng.uniform(.8,1.8,size=(len(x),len(t)))
    x[:,:,3:5] = rng.uniform(.8,1.8,size=(len(x),1,2))
    level = x[:n,-1,2:3]
    r = np.linalg.norm(q-.5,axis=1)[None]
    y = np.stack([level*r,level**2*(1.+r*r),level*(.1+r*r),level**2*(1.-.1*r*r)],axis=2)
    t = np.linspace(.29,.71,29)
    query = np.stack(np.meshgrid(t,t),-1).reshape(-1,2)
    def panel(x,q):
        return dict(x=x,q=np.broadcast_to(q,(len(x),len(q),2)),w=np.ones((len(x),len(q))),
                    sx=np.empty((len(x),0,2)),sy=np.empty((len(x),0,1)))
    return _batches(dict(panel(x[:n],q),y=y),panel(x[n:],query))[:2]


def benchmark():
    torch.set_num_threads(1)
    print('refs mode fit_s infer96_s buffers_MiB traced_peak_MiB')
    for refs in (16,512):
        train,public = _cost_panel(refs)
        for mode in mesh.MODES:
            batches = [{k:v[j:j+8] for k,v in public.items()} for j in range(0,96,8)]
            tracemalloc.start()
            model = mesh.Mesh(train,mode)
            first = model(batches[0])
            _,peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            if not torch.isfinite(first).all():
                raise ValueError('non-finite prediction')
            fit,infer = [],[]
            for _ in range(3):
                start = perf_counter()
                model = mesh.Mesh(train,mode)
                mid = perf_counter()
                values = [model(batch) for batch in batches]
                end = perf_counter()
                fit.append(mid-start)
                infer.append(end-mid)
                if not torch.isfinite(torch.cat(values)).all():
                    raise ValueError('invalid output')
            size = sum(v.numel()*v.element_size() for v in model.buffers())
            print(refs,mode,round(float(np.median(fit)),4),round(float(np.median(infer)),4),
                  round(size/2**20,4),round(peak/2**20,2),flush=True)


if __name__=='__main__':
    benchmark()
