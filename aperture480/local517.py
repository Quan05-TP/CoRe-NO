"""Private, node-scoped feature cache. Copy only finished output artifacts."""
from pathlib import Path
import os,sys,json,time,tempfile,fcntl,hashlib
from concurrent.futures import ThreadPoolExecutor
from stage import sha

def location(home):
    root=Path('/tmp')/('sparse_oa_'+str(os.getuid())+'_'+hashlib.sha256(str(home.resolve()).encode()).hexdigest()[:16])
    root.mkdir(mode=0o700,exist_ok=True)
    assert root.is_dir() and not root.is_symlink() and root.stat().st_uid==os.getuid()
    assert root.stat().st_mode&0o077==0
    return root

def transfer(pair):
    src,dst=pair
    r=src/'done.json'
    if not r.is_file():return False
    meta=json.loads(r.read_bytes())
    dst.mkdir(parents=True,exist_ok=True)
    with (dst/'copy.lock').open('a')as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if (dst/'done.json').exists():
            assert (dst/'done.json').read_bytes()==r.read_bytes()
            return True
        for name,h in sorted(meta['hashes'].items()):
            assert Path(name).name==name and name.endswith(('.npy','.npz'))
            v=dst/name
            if v.exists()and sha(v)==h:continue
            t=dst/(name+'.copy')
            q=hashlib.sha256()
            with (src/name).open('rb') as a,t.open('wb')as b:
                for piece in iter(lambda:a.read(16<<20),b''):
                    q.update(piece)
                    b.write(piece)
            assert q.hexdigest()==h and sha(t)==h
            os.replace(t,v)
        tmp=dst/'meta.copy'
        tmp.write_bytes(r.read_bytes())
        os.replace(tmp,dst/'done.json')
        print('cached',dst.parent.parent.name,dst.parent.name,dst.name,flush=True)
    return True

def fetch(home,task,bank,ttl=5400):
    deadline=time.monotonic()+ttl
    src=home/bank/task
    dest=location(home)/bank/task
    keys=('training','clean','sector2','smooth2','independent2','smooth5','mix','echo')
    queue=[(src/key/str(i),dest/key/str(i))for key in keys for i in range(4)]
    with ThreadPoolExecutor(max_workers=2)as pool:
        while queue:
            if time.monotonic()>deadline:raise TimeoutError(len(queue))
            status=list(pool.map(transfer,queue))
            queue=[p for p,ok in zip(queue,status)if not ok]
            if queue:time.sleep(5)
    print('complete',task,bank,len(keys)*4,flush=True)

def resolve(home,task,bank):
    dest=location(home)/bank/task
    if all((dest/k/str(j)/'done.json').is_file() for k in ('training','clean','sector2','smooth2',
       'independent2','smooth5','mix','echo') for j in range(4)):
        return dest
    return home/bank/task

if __name__=='__main__':
    assert sys.argv[2]in('sv','sm')
    fetch(Path(sys.argv[1]),sys.argv[2],sys.argv[3])
