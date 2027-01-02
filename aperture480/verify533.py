"""Non-disclosing tests for post-commit evaluation on artificial data."""
import hashlib,sys,json,tempfile,csv
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from collections import Counter
import torch,h5py
import numpy as np
from targets532 import extract,verify
from score533 import groups,tensor
from challenge527 import CONDITIONS
from stage import sha,put
from effects import publish

def unit(root):
    tasks='sv sm rs rm'.split()
    jobs={str(i):[]for i in range(8)}
    rows=[]
    for prefix in ('pressure','bp'):
        for task in (tasks[:2]if prefix=='pressure'else tasks):
            for j in range(5):
                item=dict(track=prefix,folder='fit',token=task+'_'+str(j),weights='0'*64)
                jobs[str(j)].append(item)
                rows.append(dict(**item,task=task,files=18 if prefix=='pressure'else 1))
    rows.extend(dict(track='bp',folder='native',token=t+'_native',weights='1'*64,task=t,files=1)for t in tasks)
    publish(root/'commitment.csv',rows)
    p=root/'jobs.json'
    put(p,dict(jobs=jobs,release='OADAT',split='test'))
    d=sha(root/'commitment.csv')
    put(root/'commitment.json',dict(plan=sha(p),table=d,release='OADAT',split='test',count=len(rows),
                                   total_files=sum(r['files']for r in rows)))
    sig,entries=verify(root,p,d,sha(p),'a'*40)
    try:verify(root,p,d,'b'*64,'a'*40)
    except AssertionError:pass
    else:raise AssertionError('bad plan digest accepted')
    todo=Counter((z['track'],z['token'],k) for i in range(8)for task,k,r in groups(entries,i)for z in r)
    expected=Counter((z['track'],z['token'],k)for z in rows
               for k in (CONDITIONS if z['track']=='pressure'else ['bp']))
    assert todo==expected and max(todo.values())==1
    src=root/'mock.h5'
    y=np.random.default_rng(442).random((5,256,256),dtype=np.float32)
    with h5py.File(src,'w')as f:
        f.create_dataset('ground_truth',data=y)
        f.create_dataset('vc_BP',data=y)
    split=root/'split.json'
    put(split,dict(mock=True))
    order=[1,4,2]
    for s in ('train','val'):
        (root/s).mkdir()
        for k in ('pressure','dense'):(root/s/(k+'.b2')).write_bytes(b'x'*16)
    with ThreadPoolExecutor(max_workers=2)as pool:
        for field in ('pressure','dense'):
            r=extract(pool,root,root,src,'sv',field,order)
            a=tensor(root/(field+'.npy'),r['sha256'],(3,256,256))
            ref=y[order]
            if field=='dense':ref=ref/ref.max(axis=(1,2),keepdims=True)
            assert np.array_equal(a.numpy(),ref)and r['repeats']==0 and not any(r['shared'].values())
    print('fixture verified',len(rows),len(todo),flush=True)

if __name__=='__main__':
    with tempfile.TemporaryDirectory()as d:unit(Path(d))
