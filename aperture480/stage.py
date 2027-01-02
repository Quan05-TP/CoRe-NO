"""Prepare ETH OADAT on shared storage. No test reference is accessed here."""
from pathlib import Path
import argparse,concurrent.futures as cf
import json,time,os,hashlib,fcntl
import numpy as np
import h5py
from fetch import FILES

TASK={
  'sv':('SCD_RawBP.h5','vc','vc'),
  'sm':('SCD_multisegment_ss_RawBP.h5','ms','vc'),
  'rs':('SWFD_semicircle_RawBP.h5','sc','sc'),
  'rm':('SWFD_multisegment_ss_RawBP.h5','ms','ms')}
SPLITS=('train','val','test')
INPUT=('sparse','signal')
TARGET=('dense','pressure')
SHAPES={'sparse':(256,256),'dense':(256,256),'pressure':(256,256)}
def sha(p):
    h=hashlib.sha256()
    with p.open('rb')as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()

def put(p,d):
    raw=json.dumps(d,sort_keys=True,ensure_ascii=True,allow_nan=False)+'\n'
    if p.exists():
        assert p.read_text()==raw,p
        return
    stage=p.with_suffix('.writing')
    stage.write_text(raw)
    os.replace(stage,p)

def wait_release(raw,task,seconds):
    name=TASK[task][0]
    p=raw/name
    n,tag=FILES[name]
    deadline=time.monotonic()+seconds
    while True:
        if p.is_file() and p.with_suffix('.receipt').is_file():
            try:
                record=json.loads(p.with_suffix('.receipt').read_text())
                assert p.stat().st_size==record['size']==n and record['etag']==tag
                assert len(record['sha256'])==64 and record['verified_ranges']>1
                return p,record
            except json.JSONDecodeError:
                pass
        if time.monotonic()>deadline:raise TimeoutError(name)
        time.sleep(5)

def splits(f,task):
    if task.startswith('s'):
        idx=np.arange(20000,dtype='int32')
        return np.split(idx,(14000,15000)),np.zeros_like(idx),None
    who=f['patientID'][:].reshape(-1)
    people,groups=np.unique(who,return_inverse=True)
    groups=groups.reshape(-1)
    assert len(who)==39228 and len(people)==14
    assert (np.bincount(groups)==2802).all()
    ids=[np.flatnonzero((groups>=a)&(groups<b)) for a,b in [(0,8),(8,9),(9,14)]]
    return ids,groups,hashlib.sha256(people.tobytes()).hexdigest()

def norm(x):
    m=x.max(axis=(-2,-1),keepdims=True)
    if not (np.isfinite(m).all() and (m>0.).all()):raise ValueError('bad image scale')
    return np.clip(x/m,-.2,1.)

def keys(task):
    _,ink,out=TASK[task]
    d=dict(sparse=ink+',ss32_BP',dense=out+'_BP',signal=ink+',ss32_raw')
    if task[0]=='s':d.update(pressure='ground_truth')
    return d

def process(arg):
    path,cache,task,field,split,ids,lo,hi=arg
    assert split!='test' or field in INPUT
    name=keys(task)[field]
    dest=cache/split/(field+'.npy')
    blob=np.load(dest,mmap_mode='r+')
    fingerprints=[]
    with h5py.File(path,'r',rdcc_nbytes=4<<20) as h:
        d=h[name]
        for j in range(lo,hi):
            rec=d[int(ids[j])].astype(np.float32,copy=False)
            if field=='signal':
                assert rec.shape[1]==(1024 if task=='sv' else 256)
                # A nonzero entry identifies a stored sensor column. Some nominal
                # ss32 arrays have 64. The controlled raw arm always takes 32.
                mask=np.any(rec!=0,axis=0)
                k=64 if task=='sm' else 32
                actual=np.arange(0,rec.shape[1],rec.shape[1]//k)
                if not np.array_equal(np.flatnonzero(mask),actual):
                    raise ValueError(('mask',task,split,j,int(mask.sum())))
                rec=rec[:,::rec.shape[1]//32].T.copy()
                assert len(rec)==32
            elif field in ('sparse','dense'):
                rec=norm(rec)
            elif not (rec.min()>=-1.e-6 and rec.max()<=1.000001):
                raise ValueError(('pressure',split,j,float(rec.min()),float(rec.max())))
            if not np.isfinite(rec).all():raise ValueError((name,split,j))
            blob[j]=rec
            fingerprints.append(hashlib.blake2b(rec.tobytes(),digest_size=16).digest())
    del blob
    return lo,hi,b''.join(fingerprints)

def field_job(pool,raw,cache,task,split,field,ids,shape):
    p=cache/split
    p.mkdir(exist_ok=True)
    dest=p/(field+'.npy')
    hashes=p/(field+'.b2')
    stamp=p/(field+'.json')
    shape=(len(ids),)+tuple(shape)
    if stamp.exists():
        m=json.loads(stamp.read_text())
        assert m['sha256']==sha(dest) and m['hashes']==sha(hashes)
        assert list(shape)==m['shape']
        return m
    t=time.perf_counter()
    arr=np.lib.format.open_memmap(dest,mode='w+',dtype='float32',shape=shape)
    del arr
    todo=[(raw,cache,task,field,split,ids,j,min(j+192,len(ids)))for j in range(0,len(ids),192)]
    body=bytearray(len(ids)*16)
    count=0
    for fut in cf.as_completed([pool.submit(process,a)for a in todo]):
        lo,hi,b=fut.result()
        body[16*lo:16*hi]=b
        count+=hi-lo
    assert count==len(ids)
    hashes.write_bytes(body)
    entry=dict(shape=list(shape),source=keys(task)[field],sha256=sha(dest),hashes=sha(hashes))
    put(stamp,entry)
    print('ready',task,split,field,shape,round(time.perf_counter()-t,2),entry['sha256'],flush=True)
    return entry

def run(raw,cache,task,seconds,workers):
    src,rec=wait_release(raw,task,seconds)
    print('verified',task,rec,flush=True)
    with h5py.File(src,'r')as h:
        ids,g,people=splits(h,task)
        specs=keys(task)
        shapes={**SHAPES,'signal':(32,int(h[specs['signal']].shape[1]))}
        for name,k in specs.items():
            assert h[k].shape[0]==len(g)
            print(name,h[k].shape,h[k].dtype,flush=True)
        assert len(set(np.concatenate(ids)))==sum(map(len,ids))==len(g)
        if task[0]=='r':assert not any(set(g[a])&set(g[b]) for a,b in zip(ids,ids[1:]))
    d=cache/task
    d.mkdir(exist_ok=True,parents=True)
    manifest=dict(release=rec,task=task,subjects=people,keys=specs,
                  active=64 if task=='sm' else 32,retained=32,shapes=shapes)
    for split,ii in zip(SPLITS,ids):
        manifest[split]=dict(indices=ii.tolist(),group=g[ii].tolist())
    put(d/'split.json',manifest)
    fields=['sparse','dense']+(['pressure','signal'] if task[0]=='s' else ['signal'])
    with cf.ProcessPoolExecutor(max_workers=workers) as pool:
        for selected in [('val','train'),('test',)]:
            for field in fields:
                if selected==('test',) and field in TARGET:continue
                for split in selected:
                    field_job(pool,src,d,task,split,field,ids[SPLITS.index(split)],shapes[field])
    audit={}
    for name in fields:
        sets=[]
        for split in SPLITS:
            if split=='test' and name in TARGET:continue
            b=(d/split/(name+'.b2')).read_bytes()
            values=set(b[i:i+16] for i in range(0,len(b),16))
            audit[split+'_'+name]=dict(duplicates=len(b)//16-len(values),
                                      shared=[len(v&values) for v in sets])
            sets.append(values)
    put(d/'audit.json',audit)
    print('finished',task,audit,flush=True)

if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('task',choices=TASK.keys())
    a.add_argument('--raw',type=Path,default=Path('raw'))
    a.add_argument('--cache',type=Path,default=Path('cache'))
    a.add_argument('--workers',type=int,default=9)
    a.add_argument('--wait',type=int,default=20000)
    opt=a.parse_args()
    opt.cache.mkdir(exist_ok=True,parents=True)
    with (opt.cache/(opt.task+'.lock')).open('a') as fp:
        fcntl.flock(fp,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(opt.raw,opt.cache,opt.task,opt.wait,opt.workers)
