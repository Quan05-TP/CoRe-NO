"""Only temporary mock archives. Never open an experiment dataset."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from . import data, public_panel as panel, runner


class Panels(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.assertEqual(sum(panel.COUNTS.values()),2406)
        small = patch.dict(panel.COUNTS,{k:2 for k in panel.TASKS})
        self.addCleanup(small.stop)
        small.start()

    def put(self, task, i, group, *, offset=0., m=None, w=None, public_only=False):
        base = self.root/task/'test'
        base.mkdir(parents=True,exist_ok=True)
        p = base/f'{i:05d}.npz'
        m = m or data.CENTERS.get(task,(None,317))[1]
        rng = np.random.default_rng(2000+i)
        n = 261 if task=='EL' else 17
        row = dict(group=group, x=rng.random((n,5),dtype='f4'),
                   q=rng.uniform(.4,.6,(m,2)).astype('f4'),
                   w=(w if w is not None else np.ones(m,'f4')),
                   sy=np.array([object()]), y8=np.array([object()]))
        if not public_only:
            row['y'] = np.broadcast_to(row['q'][:,:1]+offset,(m,panel.CHANNELS[task]))
        np.savez(p,**row)
        return p

    def test_six_systems_coverage_and_deferred_labels(self):
        for task in panel.TASKS:
            with self.subTest(task=task):
                windows = 16 if task=='CY' else 1
                groups = [f'g{i//windows}' for i in range(2*windows)]
                for i,g in enumerate(groups):
                    self.put(task,i,g,public_only=True)
                # No y member is available. Protected members require pickle
                # and would fail immediately if read during either phase.
                rows = panel.public(self.root,task)
                for i,g in enumerate(groups):
                    self.put(task,i,g)
                target = panel.labeled(self.root,task)
                self.assertEqual({r['group'] for r in rows},set(groups))
                length = dict(CY=317,HX=627,LDC=841).get(task,256)
                for a,b in zip(rows,target):
                    self.assertEqual(a['y'].shape,(length,panel.CHANNELS[task]))
                    self.assertFalse(a['y'].any())
                    for k in ('x','q','w','group','sx','sy'):
                        np.testing.assert_array_equal(a[k],b[k])
                    np.testing.assert_array_equal(b['y'][:,0],b['q'][:,0])
                    self.assertFalse(a['sy'].size)
                    self.assertFalse(a['sx'].size)
                    self.assertEqual(a['x'].shape,(256 if task=='EL' else 17,8))
                c = panel.CHANNELS[task]
                stats = (np.zeros(c),np.ones(c),np.zeros(1),np.ones(1))
                batch = runner.visible(data._packed(rows,stats,'cpu'))
                self.assertNotIn('y',batch)
                self.assertEqual(batch['q'].shape,(2,length,2))
                self.assertFalse(batch['sy'].numel())

    def test_one_cylinder_window_by_salted_name(self):
        weights = np.array([2.,3.,10.],'f4')
        paths = [self.put('CY',i,f'g{i%2}',m=3,w=weights,offset=i) for i in range(32)]
        ordered = sorted(paths,key=lambda p:data._hash(f'{data.DATA_SEED}|CY|test|'+p.name))
        expected = {}
        for p in ordered:
            i = int(p.stem)
            expected.setdefault(f'g{i%2}',i)
        rows = panel.labeled(self.root,'CY')
        self.assertEqual([r['group'] for r in rows],list(expected))
        for r,i in zip(rows,expected.values()):
            np.testing.assert_array_equal(r['w'],weights)
            np.testing.assert_array_equal(r['y'][:,0],r['q'][:,0]+i)
        self.put('CY',0,'g1',m=3,w=weights)
        with self.assertRaisesRegex(ValueError,'multiplicity'):
            panel.public(self.root,'CY')

    def test_systematic_mass_and_reproducibility(self):
        weights = np.array([0.,1.,0.,2.,5.,0.],'f4')
        for i in range(2):
            self.put('PO',i,f'g{i}',m=6,w=weights)
        public = panel.public(self.root,'PO')
        labeled = panel.labeled(self.root,'PO')
        for i in range(2):
            self.put('PO',i,f'g{i}',m=6,w=weights,offset=100.)
        changed = panel.labeled(self.root,'PO')
        for a,b,c in zip(public,labeled,changed):
            np.testing.assert_array_equal(a['q'],c['q'])
            np.testing.assert_array_equal(a['q'],b['q'])
            np.testing.assert_array_equal(a['w'],np.full(256,1./256))
            counts = np.unique(a['q'],axis=0,return_counts=True)[1]
            self.assertEqual(sorted(counts),[32,64,160])
            np.testing.assert_allclose(c['y']-b['y'],100.)

    def test_overlap_counts_center_and_unknown_system(self):
        self.put('HX',0,'first')
        with self.assertRaisesRegex(ValueError,'incomplete'):
            panel.public(self.root,'HX')
        self.put('HX',1,'second')
        for fn in (panel.public,panel.labeled):
            with self.assertRaisesRegex(ValueError,'train/validation'):
                fn(self.root,'HX',exclude=['first'])
        self.put('HX',1,'second',m=626)
        with self.assertRaisesRegex(ValueError,'unexpected center'):
            panel.public(self.root,'HX')
        with self.assertRaisesRegex(ValueError,'unsupported'):
            panel.public(self.root,'Lake')
