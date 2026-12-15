"""CPU-only synthetic checks. No checkpoints or campaign inputs required."""
from hashlib import sha256
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import torch

ROOT = str(Path(__file__).resolve().parents[1])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from universal import evaluate, fit
from universal.stress import Probe
from universal.test_model import _view
from followup.test_panel import airfoils


NAMES = set('Unified DropCorrection DropDirect DropKernel Blind Equal RidgeOnly '
            'AnchorOnly CorrectedOnly Half Noise Expected'.split())


def setup(task):
    torch.manual_seed(50)
    tr = _view(task, variable=task!='CH')
    tr.n = len(tr.x)
    tr.groups = np.arange(tr.n)//2
    tr.xm, tr.xs = np.zeros(tr.din, 'f'), np.ones(tr.din, 'f')
    device = torch.device('cpu')
    nets = {}
    for name in fit.variants(task):
        nets[name] = fit.models(tr, device, 16, nets.get('Anchor'), name).eval()
    field = fit.Field(tr, nets, device)
    risk = np.arange(1., 7.)/21.
    row = dict(blind=[.2, .8, 0., 0., 0., 0.], raw=risk.tolist(), risk=risk.tolist())
    field.set_weights(dict(experts=field.keys, channels=[row]*tr.dout))
    x = torch.tensor(tr.x[:3])
    q = torch.rand(len(x), 27, 2)
    return Probe(field), x, q


class TestStress(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.addClassCleanup(torch.set_num_threads, threads)

    @torch.no_grad()
    def test_frozen_replay_and_replacement(self):
        for task in ('CH', 'AR', 'AA', 'AG'):
            with self.subTest(task=task):
                p, x, q = setup(task)
                m = p.model
                normal = m.fields(x, q)
                before = {k:v.clone() for k,v in m.weights.items()}
                y = p.fields(x, q)
                self.assertEqual(set(y), NAMES)
                torch.testing.assert_close(y['Unified'], normal['Unified'], atol=0, rtol=0)
                torch.testing.assert_close(y['Blind'], normal['Blind'], atol=0, rtol=0)
                torch.testing.assert_close(y['Equal'], normal['ExtendedMean' if m.fixed else 'Average'])
                torch.testing.assert_close(y['RidgeOnly'], normal['ExtendedKernel' if m.fixed else 'Kernel'])
                torch.testing.assert_close(m.weights, before, atol=0, rtol=0)
                points = m.at.expand(len(x), -1, -1) if m.fixed else q
                def ext(t):
                    return m.ext.at(q,t) if m.fixed else t
                for name, key in [('AnchorOnly','Anchor'),('CorrectedOnly','Correction')]:
                    torch.testing.assert_close(y[name], ext(m.nets[key](x,points)))
                for method, substitute in [('Correction','Anchor'), ('Direct','Anchor'),
                                           ('Kernel','KernelBlind')]:
                    weights = before['risk'].clone()
                    weights[:, m.keys.index(substitute)] += weights[:, m.keys.index(method)]
                    weights[:, m.keys.index(method)] = 0
                    expect = ext((m.stack(x,points)*weights).sum(-1))
                    torch.testing.assert_close(y['Drop'+method], expect, rtol=1e-4, atol=2e-6)
                for key, xx in p.perturbations(x).items():
                    torch.testing.assert_close(y[key],m.fields(xx,q)['Unified'])
                split = p.fields(x, q[:, ::3])
                for key in NAMES:
                    torch.testing.assert_close(split[key], y[key][:, ::3], rtol=2e-4, atol=2e-5)

    def test_imputation_and_mask(self):
        p, x, _ = setup('AR')
        net = p.model.nets['Correction']
        original = x.clone()
        readings = p.perturbations(x)
        torch.testing.assert_close(x, original)
        pred = net.expected(x)
        actual = x[:,net.ids,-1]
        half = readings['Half'][:,net.ids,-1]
        torch.testing.assert_close(half[:, ::2], pred[:, ::2])
        torch.testing.assert_close(half[:, 1::2], actual[:, 1::2])
        torch.testing.assert_close(readings['Expected'][:,net.ids,-1], pred)
        self.assertEqual(int(net.innovations(readings['Expected']).count_nonzero()),0)
        x[:, net.ids[0], 7:] = 0.
        for edited in p.perturbations(x).values():
            torch.testing.assert_close(edited[..., :-1],x[..., :-1])
            torch.testing.assert_close(edited[..., -1][x[...,7]==0],x[..., -1][x[...,7]==0])

    def test_noise_pair_and_rng(self):
        p, x, _ = setup('CH')
        x[1] = x[0]
        x[1,:,8] = x[0,:,8].reshape(-1,8).roll(2,1).flatten()
        x[1,:,9] = 0.
        before = torch.random.get_rng_state()
        altered = p.perturbations(x)['Noise']
        shuffled = p.perturbations(x[[2,0]])['Noise']
        torch.testing.assert_close(altered[[2,0]], shuffled, atol=0, rtol=0)
        torch.testing.assert_close(before, torch.random.get_rng_state())
        eps = altered[..., -1]-x[..., -1]
        torch.testing.assert_close(eps[0],eps[1],atol=2.e-7,rtol=1.e-5)
        self.assertFalse(torch.equal(eps[1],eps[2]))

    @torch.no_grad()
    def test_integrates_with_scorers(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            p, _, _ = setup('AR')
            folder = root/'AR'/'test'
            folder.mkdir(parents=True)
            x = airfoils().float().numpy()
            q = np.random.default_rng(8).random((3,40,2)).astype('f')
            mask = np.ones(q.shape[:2],bool)
            for name, arr in dict(x=x, q=q, y=np.zeros((3,40,4),'f'),
                                  group=np.array(['a','b','c']), weight=mask.astype('f'),
                                  core=mask, wall=~mask, mask=mask).items():
                np.save(folder/(name+'.npy'), arr, allow_pickle=False)
            result = evaluate.airfoil(p, root, chunk=17)
            self.assertEqual(set(result), NAMES | {'Augmented','Lift'})
            p, _, _ = setup('CH')
            folder = root/'CH'
            folder.mkdir()
            groups = np.repeat(['test-id-0','test-ood-1'],2)
            diag = folder/'test_transport.npz'
            np.savez(diag, integrated_flux=np.zeros((4,3)), initial_profile=np.zeros((4,2)),
                     group=groups)
            (folder/'provenance.json').write_text(json.dumps(
                dict(test_transport_sha256=sha256(diag.read_bytes()).hexdigest())), encoding='utf8')
            np.savez(folder/'test.npz', x=p.tr.x[:4], q=p.tr.q[:8],
                     y=np.zeros((4,8,1),'f'), group=groups)
            result = evaluate.ordinary(p, fit.View(root,'CH','test',p.tr), chunk=5)
            self.assertEqual(set(result), NAMES)
            self.assertTrue(all(r['groups']==2 and 'thermal' in r for r in result.values()))


if __name__ == '__main__':
    unittest.main()
