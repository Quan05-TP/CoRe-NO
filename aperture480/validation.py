"""Aggregate validation-only comparisons. No test paths or predictions are opened."""
import sys,json,csv,io
from pathlib import Path
import numpy as np
from stage import sha,put
from effects import publish

def check(root,task):
    d=root/'cache'/task
    for split in ('train','val'):
        for field in ('sparse','dense','pressure','signal'):
            f=d/split/(field+'.npy')
            meta=json.loads(f.with_suffix('.json').read_bytes())
            assert sha(f)==meta['sha256']
            if split=='train':
                a=np.load(f,mmap_mode='r')
                z=np.load(root/'preview'/task/(field+'.npy'),mmap_mode='r')
                assert np.array_equal(a[:2304],z)
    rev=json.loads((d/'audit.json').read_bytes())
    for items in rev.values():
        assert not any(items['shared'])
    print('prefix and split',task,'verified')
    return d

def brief(root,dest):
    rows=[]
    for task in ('sv','sm'):
        d=check(root,task)
        ref=np.load(d/'val'/'dense.npy',mmap_mode='r')
        def compute(pred):
            e=(pred-ref).astype('float64')
            return float(np.mean(np.sqrt(np.mean(e**2,axis=(1,2))))),float(np.mean(np.abs(e)))
        for key in ('input','native'):
            p=d/'val'/'sparse.npy' if key=='input' else root/'native'/task/'val.npy'
            cfg=json.loads(p.with_suffix('.json').read_bytes())
            assert sha(p)==cfg['sha256']
            pred=np.load(p,mmap_mode='r')
            assert len(pred)==1000 and pred.shape==ref.shape
            rmse,mae=compute(pred)
            rows.append(dict(task=task,name=key,seed='',rmse=rmse,mae=mae,steps='',batch='',parameters='',
                             train='',inference=cfg.get('elapsed',''),sha256=cfg['sha256']))
        for path in sorted((root/'imageval').glob(task+'_*.json')):
            cfg=json.loads(path.read_bytes())
            f=path.with_suffix('.npz')
            assert cfg['outputs']==sha(f) and cfg['weights']==sha(path.with_suffix('.pt'))
            assert not cfg['early'] and cfg['task']==task and cfg['batch']==16 and cfg['seconds']==780
            with np.load(f) as z:
                rmse,mae=compute(z['pred'])
                assert abs(rmse-cfg['rmse'])<1.e-6
            rows.append(dict(task=task,name=cfg['method'],seed=cfg['seed'],rmse=rmse,mae=mae,
                        steps=cfg['steps'],batch=cfg['batch'],parameters=cfg['parameters'],train=cfg['train'],
                        inference=cfg['inference'],sha256=cfg['outputs']))
    assert len(rows)==12
    publish(dest,rows)

if __name__=='__main__':
    root=Path(sys.argv[1])
    brief(root,root/'imageval'/'summary.csv')
