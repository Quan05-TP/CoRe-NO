"""Offline tests using synthetic rows only. Run from the repository root."""
import io
import json
from pathlib import Path
import tempfile
import unittest
import zipfile

import numpy as np

from zero423 import episodes
from zero423.followup import cohort as c


def put(path, obj):
    path.write_text(json.dumps(obj), encoding='utf8')
    return c.digest(path)


def fixture(root):
    folder = root / 'data'
    pins = {}
    side = np.linspace(0, 1, 65, dtype='f')
    q = np.stack(np.meshgrid(side, side), -1).reshape(-1, 2)
    for sparse, dense, k in [('LDC', 'LDN', 42), ('HX', 'HXN', 40)]:
        sensor, _ = c.public_data.sensors(q, k)
        for task in (sparse, dense):
            path = folder / task
            path.mkdir(parents=True)
            splits = {}
            for part, n in [('train', 20), ('val', 3)]:
                if task == dense and part == 'train':
                    continue
                rows = np.arange(n, dtype='f')[:, None, None]
                pts = q[sensor] if task == sparse else q
                file = path / (part+'.npz')
                np.savez(file, x=rows+np.ones((n, 6, 3), 'f'), y=pts[None, :, :1]+rows,
                         q=pts, group=np.asarray([part+str(i) for i in range(n)]))
                splits[part] = dict(sha256=c.digest(file))
            pins[task] = put(path / 'provenance.json', dict(task=task, splits=splits))
    cache = root / 'air-cache'
    cache.mkdir()
    names = [f'airFoil2D_SST_25_0_{i}_2_3'+('' if i < 150 else '_4') for i in range(1000)]
    manifest = {key+'_'+split:subset for key in ('full', 'reynolds','aoa')
                for split, subset in [('train',names[:504]), ('test',names[504:])]}
    manifest_hash = put(cache / 'manifest.json', manifest)
    plan, held = c._air_plan(manifest)
    x = np.zeros((240,9), 'f')
    x[:16,7:9] = 1
    sample = io.BytesIO()
    np.savez(sample, x=x, q=np.zeros((5,2),'f'), y=np.ones((5,4),'f'),
             core=np.asarray([True,True,True,False,True]), wall=np.asarray([True,False,False,False,False]),
             weight=np.arange(5, dtype='f'))
    file = cache/'cases-0000.zip'
    with zipfile.ZipFile(file,'x',compression=zipfile.ZIP_DEFLATED) as z:
        for name in held:
            z.writestr(name+'.npz',sample.getvalue())
    certificate = put(cache/'complete.json', dict(batches=[dict(file=file.name, sha256=c.digest(file))]))
    splits = {}
    for part in ('train','val'):
        path = folder / 'AR' / part
        path.mkdir(parents=True)
        cases = plan[part]
        n = len(cases)
        values = dict(case=cases, geometry=[c.data.air_case(k)[0] for k in cases],
                      x=np.repeat(x[None], n, 0), q=np.zeros((n,256,2),'f'),
                      y=np.zeros((n,256,4),'f'), core=np.zeros((n,256),bool),
                      weight=np.ones((n,256),'f'), wall=np.zeros((n,256),bool), mask=np.ones((n,256),bool))
        values['y'][[k in held for k in cases]] = 777  # A sentinel must never enter any fit tensor.
        for k, v in values.items():
            np.save(path/(k+'.npy'), v, allow_pickle=False)
        splits[part] = dict(sha256={p.name:c.digest(p) for p in path.glob('*.npy')})
    pins['AR'] = put(folder/'AR'/'provenance.json',dict(task='AR',splits=splits,
                     manifest_sha256=manifest_hash,cache_certificate=certificate))
    (root/'results').mkdir()
    put(root/'results'/'manifest.json',dict(data=pins))


class Cohorts(unittest.TestCase):
    def test_phases(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)/'original'
            target = Path(tmp)/'new'
            fixture(root)
            with self.assertRaises(ValueError):
                c.prepare(root,target,'score')
            # Withhold dense and cached fields physically during fit.
            paths = [root/'data'/t/'val.npz' for t in ('LDN','HXN')] + [root/'air-cache'/'cases-0000.zip']
            for path in paths:
                path.rename(path.with_suffix('.hold'))
            a = c.prepare(root,target,'fit')
            self.assertEqual(a,c.prepare(root,target,'fit'))
            self.assertFalse(list(target.glob('*/test.npz')))
            self.assertNotIn('airFoil2D',json.dumps(a))
            self.assertEqual([a['AR'][k]['count'] for k in ('train','val','test')],[319,35,150])
            for path in paths:
                path.with_suffix('.hold').rename(path)
            b = c.prepare(root,target,'score')
            self.assertEqual(b,c.prepare(root,target,'score'))
            for task in c.TASKS:
                tr = episodes.View(target,task,'train')
                va = episodes.View(target,task,'val',tr)
                te = episodes.View(target,task,'test',tr)
                self.assertFalse(set(va.groups) & set(te.groups))
                self.assertEqual(a[task]['train'],b[task]['train'])
                self.assertEqual(a[task]['val'],b[task]['val'])
                if task == 'AR':
                    self.assertFalse((tr.y == 777).any() or (va.y == 777).any())
                    np.testing.assert_array_equal(te.mask.sum(1),3)
                    np.testing.assert_array_equal(te.weight[0,:3],[1,2,4])
            with (target/'AR'/'train.npz').open('ab') as f:
                f.write(b'changed')
            with self.assertRaises(ValueError):
                c.prepare(root,target,'score')

    def test_group_and_subsample(self):
        group = np.asarray(['case'+str(i//3) for i in range(60)])
        tr, va = c._select('HX',group)
        self.assertEqual(len(va),6)
        self.assertFalse(set(group[tr]) & set(group[va]))
        self.assertEqual(set(group[va]),set(group[::-1][c._select('HX',group[::-1])[1]]))
        z = dict(x=np.zeros(1),core=np.ones(9000,bool),wall=np.zeros(9000,bool),
                 q=np.arange(9000),y=np.arange(9000),weight=np.arange(9000))
        first = c._sample(z,'case',z['x'])
        self.assertEqual(len(np.unique(first[0])),4096)
        np.testing.assert_array_equal(first,c._sample(z,'case',z['x']))
        with self.assertRaises(ValueError):
            c._sample(z,'case',np.ones(1))


if __name__ == '__main__':
    unittest.main()
