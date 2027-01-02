"""Post-commitment access to OADAT evaluation references on the compute host.

Keep staging and inference independent from the target path. No script calls
this implicitly. An operator must first compare the public commit on the
remote branch with the local commitment and supply the two verified hashes.
"""
import concurrent.futures as cf
from pathlib import Path
import csv,fcntl,hashlib,json,os,re,sys,time
import numpy as np
import h5py
from stage import TASK,wait_release,splits,keys,norm,put,sha

def verify(root,plan,table_hash,plan_hash,git):
    assert __debug__ and re.fullmatch('[a-f0-9]{40}',git)
    p=root/'commitment.csv'
    cfg=json.loads((root/'commitment.json').read_bytes())
    assert cfg['split']=='test' and cfg['release']=='OADAT'
    assert sha(plan)==plan_hash==cfg['plan'] and sha(p)==table_hash==cfg['table']
    with p.open(newline='')as f:
        records=list(csv.DictReader(f))
    obj=json.loads(plan.read_bytes())
    assert obj['split']=='test' and obj['release']=='OADAT'
    expect={(r['track'],r['folder'],r['token'],r['weights']) for slot in obj['jobs'].values()for r in slot}
    others=[r for r in records if r['folder']=='native']
    assert sorted(r['task']for r in others)==sorted(TASK)
    got={(r['track'],r['folder'],r['token'],r['weights'])for r in records if r['folder']!='native'}
    assert got==expect and len(got)+4==len(records)==cfg['count']
    assert cfg['total_files']==sum(int(r['files'])for r in records)
    assert {r['task']for r in records if r['track']=='pressure'}=={'sv','sm'}
    assert {r['task']for r in records if r['track']=='bp'and r['folder']!='native'}==set(TASK)
    return dict(git=git,table=table_hash,plan=plan_hash),records

def establish(root,plan,table_hash,plan_hash,git):
    info,rows=verify(root,plan,table_hash,plan_hash,git)
    # Check every entry in the immutable prediction inventory again.
    from ledger529 import inventory
    verified=inventory(root,plan,rehash=False)
    assert [{k:str(v)for k,v in r.items()}for r in verified]==rows
    put(root/'released.json',info)
    print('verified',info,len(rows),flush=True)

def authorize(root,plan):
    cfg=json.loads((root/'released.json').read_bytes())
    return verify(root,plan,cfg['table'],cfg['plan'],cfg['git'])

def chunk(args):
    src,k,target,selected,start,end,is_bp=args
    dest=np.load(target,mmap_mode='r+',allow_pickle=False)
    stamps=[]
    with h5py.File(src,'r',rdcc_nbytes=4<<20)as h:
        d=h[k]
        for j in range(start,end):
            v=d[int(selected[j])].astype('float32',copy=False)
            assert v.shape==(256,256)and np.isfinite(v).all()
            if is_bp:v=norm(v)
            else:assert v.min()>=-1.e-6 and v.max()<=1.000001
            dest[j]=v
            stamps.append(hashlib.blake2b(v.tobytes(),digest_size=16).digest())
    del dest
    return start,end,b''.join(stamps)

def fingerprints(buf):
    assert len(buf)%16==0
    return set(buf[i:i+16] for i in range(0,len(buf),16))

def extract(pool,base,folder,src,task,field,idx):
    q=folder/(field+'.npy')
    meta=q.with_suffix('.json')
    k=keys(task)[field]
    shape=[len(idx),256,256]
    if meta.exists():
        rec=json.loads(meta.read_bytes())
        assert rec['sha256']==sha(q) and rec['shape']==shape and rec['field']==k
        assert rec['split']==sha(base/'split.json')
        return rec
    t=time.perf_counter()
    tmp=q.with_suffix('.writing')
    data=np.lib.format.open_memmap(tmp,mode='w+',shape=tuple(shape),dtype=np.float32)
    del data
    stamps=bytearray(len(idx)*16)
    pending=[pool.submit(chunk,(src,k,tmp,idx,j,min(j+128,len(idx)),field=='dense'))
              for j in range(0,len(idx),128)]
    count=0
    for fut in cf.as_completed(pending):
        u,v,buf=fut.result()
        assert len(buf)==16*(v-u)
        stamps[u*16:v*16]=buf
        count+=v-u
    assert count==len(idx)
    held=fingerprints(bytes(stamps))
    prior={s:fingerprints((base/s/(field+'.b2')).read_bytes())for s in ('train','val')}
    overlap={s:len(a&held)for s,a in prior.items()}
    os.replace(tmp,q)
    rec=dict(task=task,shape=shape,field=k,split=sha(base/'split.json'),sha256=sha(q),
             repeats=len(idx)-len(held),shared=overlap)
    put(meta,rec)
    print('prepared',task,field,round(time.perf_counter()-t,2),rec,flush=True)
    return rec

def prepare(root,plan,task,workers):
    assert task in TASK and 0<workers<=16
    info,_=authorize(root,plan)
    home=root.parent
    base=home/'cache'/task
    splitrec=json.loads((base/'split.json').read_bytes())
    src,release=wait_release(home/'raw',task,0)
    assert release==splitrec['release']
    with h5py.File(src,'r')as h:
        partition,group,people=splits(h,task)
        idx=partition[2]
        assert people==splitrec['subjects']
        for part,ids in zip(('train','val','test'),partition):
            assert splitrec[part]['indices']==ids.tolist()and splitrec[part]['group']==group[ids].tolist()
    assert len(idx)==(5000 if task[0]=='s'else 14010)
    dest=root/'references'/task
    dest.mkdir(parents=True,exist_ok=True)
    with (dest/'prepare.lock').open('a')as fp:
        fcntl.flock(fp,fcntl.LOCK_EX)
        with cf.ProcessPoolExecutor(max_workers=workers)as pool:
            fields=['dense','pressure']if task[0]=='s'else ['dense']
            rec={k:extract(pool,base,dest,src,task,k,idx)for k in fields}
        put(dest/'complete.json',dict(authorization=info,records=rec))
    print('complete',task,flush=True)

def confirm(root,plan):
    info,_=authorize(root,plan)
    a={}
    for task in TASK:
        folder=root/'references'/task
        v=json.loads((folder/'complete.json').read_bytes())
        assert v['authorization']==info
        for k,s in v['records'].items():
            assert s['sha256']==sha(folder/(k+'.npy'))
            assert json.loads((folder/(k+'.json')).read_bytes())==s
        a[task]=v['records']
    for key in ('pressure','dense'):
        assert a['sv'][key]['sha256']==a['sm'][key]['sha256'],key
    put(root/'references'/'verified.json',dict(authorization=info,arrays=a))
    print('reference pairs verified',flush=True)

if __name__=='__main__':
    if not __debug__:raise RuntimeError('assertions required')
    mode=sys.argv[1]
    root,plan=map(Path,sys.argv[2:4])
    if mode=='release':establish(root,plan,*sys.argv[4:])
    elif mode=='extract':prepare(root,plan,sys.argv[4],int(sys.argv[5]))
    elif mode=='confirm':confirm(root,plan)
    else:raise ValueError(mode)
