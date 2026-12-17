"""CPU-only synthetic checks. No experiment directories or target data needed."""
from contextlib import ExitStack, redirect_stdout
import io
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import zipfile

import numpy as np
import torch

from fieldcv import center_confirm as cc
from recovery import center_gpu_score as sc


def write(path, value):
    path.write_bytes(sc.encode(value))


def fixture(tmp):
    """Tiny artificial inputs with different node counts and varying scales."""
    plan = dict(tasks={},metric='synthetic',batch=16,sensors=0,reference_count=16)
    files,stats,records = {},{},{}
    for t,c in [('HX',4),('LDC',3)]:
        files[t] = {}
        task = dict(splits={},channels=list(range(c)))
        plan['tasks'][t] = task
        for part,n,q in [('train',4,2),('test',17,3)]:
            paths = []
            task['splits'][part] = dict(x=[n,6,3],q=[q,2],y=[n,q,c],groups=n)
            for i in range(n):
                p = tmp/f'{t}-{part}-{i}.npz'
                np.savez(p,x=np.zeros((6,8),'f4'),q=np.full((q,2),.5,'f4'),
                         group=f'{part}-{i}',w=np.ones(q),sx=np.empty((0,2)),
                         sy=np.empty((0,1)),y=np.full((q,c),i+1,'f4'))
                paths.append((p,sc.run.digest(p)))
            files[t][part] = paths
        for s in sc.SEEDS:
            stats[t,s] = np.arange(c,dtype='f8'),np.arange(1,c+1.),np.zeros(1),np.ones(1)
    for _,_,_,k in sc.order():
        records[k] = dict(key=k,steps=2000,seconds=90.,peak=42,loss=-.125,params=3,weight='a'*64)
    return plan,files,stats,records


class ScoreChecks(unittest.TestCase):
    def test_blind_prediction_ledger_and_axes(self):
        with TemporaryDirectory() as d, ExitStack() as ctx:
            root = Path(d)
            plan,files,stats,records = fixture(root)
            self.assertEqual(len(records),160)
            observed = []
            decoded = []
            def fake_model(out,task,seed,name,key,receipt):
                observed.append(key)
                def net(b):
                    self.assertNotIn('y',b)
                    self.assertFalse(b['acquisition'])
                    self.assertEqual(b['sy'].numel(),0)
                    self.assertLessEqual(len(b['x']),16)
                    value = sc.MODELS.index(name)+seed/1000.
                    return dict(mean=torch.full((*b['q'].shape[:2],4),value))
                return net
            sample = sc.sample
            def guarded(path,digest,fields):
                if '-test-' in path.name and 'y' in fields:
                    self.assertEqual(observed,[k for _,_,_,k in sc.order()])
                    decoded.append(path)
                return sample(path,digest,fields)
            ctx.enter_context(patch.object(sc,'sample',side_effect=guarded))
            ctx.enter_context(patch.object(sc.gpu,'DEV',torch.device('cpu')))
            ctx.enter_context(patch.object(sc,'load_model',side_effect=fake_model))
            ctx.enter_context(redirect_stdout(io.StringIO()))
            ledger,groups = sc.predict_all(root,root,plan,records,files,stats)
            self.assertEqual(decoded,[])
            self.assertEqual(sc.sha(sc.encode(groups['HX'])),cc.sha(cc.encode(groups['HX'])))
            partial = dict(ledger)
            partial.popitem()
            with self.assertRaisesRegex(ValueError,'incomplete'):
                sc.read_losses(root,plan,files,groups,partial)
            changed = dict(ledger)
            key = next(reversed(changed))
            changed[key] = dict(ledger[key],prediction_sha256='b'*64)
            with self.assertRaisesRegex(ValueError,'prediction changed'):
                sc.read_losses(root,plan,files,groups,changed)
            self.assertEqual(decoded,[])
            values,_ = sc.read_losses(root,plan,files,groups,ledger)
            self.assertEqual(len(decoded),34)
            for t,c in [('HX',4),('LDC',3)]:
                a = values[t]
                self.assertEqual(a.shape,(16,5,17,c+1))
                self.assertEqual(a.dtype,np.float64)
                y = np.broadcast_to(np.arange(1,18.)[:,None,None],(17,3,c))
                sd = np.full(c,np.std(np.arange(1,5.)))
                for i,j in [(0,0),(15,1),(8,4)]:
                    mu,scale = stats[t,sc.SEEDS[j]][:2]
                    value = np.float32(i+sc.SEEDS[j]/1000.)
                    pred = np.broadcast_to(mu+value*scale,y.shape)
                    np.testing.assert_array_equal(a[i,j],cc.losses(pred,y,sd))

    def test_frozen_weight_and_policy_barrier(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            plan,_,_,records = fixture(root)
            args = SimpleNamespace(out=root,plan=root/'plan',root=root)
            config = dict(atlas={'model':'sha'},code='abc')
            write(root/'policy.json',config)
            for k,r in records.items():
                (root/(k+'.pt')).write_bytes(k.encode())
                r['weight'] = sc.sha(k.encode())
                write(root/(k+'.json'),r)
            with patch.object(sc.gpu,'policy',return_value=plan):
                lock = dict(code=config['atlas'])
                with self.assertRaises(FileNotFoundError):
                    sc.frozen_gate(args,lock)
                write(root/'freeze.json',dict(policy=sc.run.digest(root/'policy.json'),records=records))
                self.assertEqual(len(sc.frozen_gate(args,lock)[1]),160)
                with self.assertRaisesRegex(ValueError,'code or plan'):
                    sc.frozen_gate(args,dict(code={}))
                next(root.glob('*.pt')).write_bytes(b'changed')
                with self.assertRaisesRegex(ValueError,'changed fit'):
                    sc.frozen_gate(args,lock)

    def test_assembled_archive_requires_full_review(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            matrix = root/'matrix'
            matrix.write_bytes(b'synthetic')
            rows = [dict(id=str(i),stage='fit' if i<925 else 'tune') for i in range(1321)]
            ids = [r['id'] for r in rows]
            lock = dict(ids=ids,smoke=0,manifest=sc.run.digest(matrix),
                        inputs={t:'h' for t in sc.episodes.TASKS})
            write(root/'lock.json',lock)
            write(root/'freeze.json',dict.fromkeys(ids,{}))
            a = dict(files_present=True,lock=True,freeze=True,failure_logs=[],
                     migration_log=True,imports_log=False,manifest=lock['manifest'],
                     lock_sha256=sc.run.digest(root/'lock.json'),
                     freeze_sha256=sc.run.digest(root/'freeze.json'))
            for k,n in [('done',1321),('scored',925),('scores',925)]:
                a[k] = dict(expected=n,present=n,missing=[],unexpected=[])
            write(root/'audit.json',a)
            archive = root/'mock.zip'
            with zipfile.ZipFile(archive,'w') as z:
                for name in ['lock.json','freeze.json']:
                    z.write(root/name,'run_gg/'+name)
                z.write(root/'audit.json','review/audit.json')
                z.writestr('run_gg/report/issues.txt','')
                for sub,n,ext in [('done',1321,'json'),('scored',925,'json'),('scores',925,'csv')]:
                    for i in range(n):
                        z.writestr(f'run_gg/{sub}/{i}.{ext}','')
            complete = root/'complete.json'
            write(complete,dict(fits=1321,scores=925,archive=str(archive),review=str(root),
                                bytes=archive.stat().st_size,sha256=sc.run.digest(archive),
                                freeze=a['freeze_sha256']))
            with patch.object(sc.run,'manifest',return_value=rows),patch.object(sc.run,'MATRIX',matrix):
                self.assertEqual(sc.formal_gate(complete,root)[0],lock)
                write(root/'audit.json',dict(a,scored=dict(a['scored'],present=924)))
                with self.assertRaisesRegex(ValueError,'coverage'):
                    sc.formal_gate(complete,root)

    def test_compact_publication(self):
        with TemporaryDirectory() as d, ExitStack() as ctx:
            out = Path(d)
            args = SimpleNamespace(out=out,complete=None,atlas=None)
            plan,files,stats,records = fixture(out)
            errors = {t:np.ones((16,5,17,c+1)) for t,c in [('HX',4),('LDC',3)]}
            for name,value in [('device_count',1),('get_device_name','A800')]:
                ctx.enter_context(patch.object(torch.cuda,name,return_value=value))
            ctx.enter_context(patch.object(sc.run,'init_worker'))
            for name,value in [('formal_gate',({},{})),('frozen_gate',(plan,records,{})),
                               ('prepare',(stats,files)),('predict_all',(records,dict.fromkeys(sc.TASKS,[]))),
                               ('read_losses',(errors,{}))]:
                ctx.enter_context(patch.object(sc,name,return_value=value))
            ctx.enter_context(redirect_stdout(io.StringIO()))
            sc.score(args)
            dest = out/'score'
            meta = sc.read(dest/'manifest.json')
            self.assertEqual(meta['models'],list(sc.MODELS))
            self.assertEqual(meta['seeds'],list(sc.SEEDS))
            self.assertEqual(meta['errors_sha256'],sc.run.digest(dest/'errors.npz'))
            with np.load(dest/'errors.npz',allow_pickle=False) as data:
                self.assertEqual(set(data.files),set(sc.TASKS))
                for t in sc.TASKS:
                    np.testing.assert_array_equal(errors[t],data[t])
            with self.assertRaisesRegex(ValueError,'already scored'):
                sc.score(args)


if __name__=='__main__':
    unittest.main()
