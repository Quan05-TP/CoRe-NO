"""Resume only verified ranges of the public ETH OADAT files on shared storage."""
import concurrent.futures as cf
from pathlib import Path
import os, hashlib, json, argparse, time, threading, fcntl
import requests

BASE = "https://libdrive.ethz.ch/public.php/dav/files/i974KegIjhJJxkK/"
FILES = {
    'SCD_multisegment_ss_RawBP.h5': (69874473665, 'bb297490ba061721b51d77efa889b38a'),
    'SWFD_multisegment_ss_RawBP.h5': (72996560853, 'b8538546ba1c546919007e110304b08b'),
    'SCD_RawBP.h5': (102075450068, '0327d8443d55c358e9e0284108e720e8'),
    'SWFD_semicircle_RawBP.h5': (92165487319, 'ee3a0d55edbdc20f215f6211e2765ad9'),
    'SWFD_multisegment_RawBP.h5': (45917345534, '02f832748f6722033472397e608dfddb'),
    'OADAT_v2.h5': (59206, '3e8afcf5503d808fa43844d4370dce66'),
}
BLOCK = 32 << 20
LOCAL = threading.local()

def read_part(name, start, end):
    n, tag = FILES[name]
    if not hasattr(LOCAL, 'session'):
        LOCAL.session = requests.Session()
    with LOCAL.session.get(BASE + name, stream=True, timeout=(18, 100),
          headers={'Range':f'bytes={start}-{end-1}', 'If-Match':f'"{tag}"',
                   'Accept-Encoding':'identity', 'X-Requested-With':'XMLHttpRequest'}) as r:
        r.raise_for_status()
        if (r.status_code != 206 or r.headers.get('Content-Range') != f'bytes {start}-{end-1}/{n}'
            or r.headers.get('ETag', '').strip('"') != tag):
            raise ValueError((r.status_code, r.headers.get('Content-Range'), r.headers.get('ETag')))
        b = r.content
        if len(b) != end-start:
            raise IOError('short range')
        if start == 0 and not b.startswith(b'\x89HDF\r\n\x1a\n'):
            raise IOError('not HDF5')
        return b

def sha(b):
    return hashlib.sha256(b).hexdigest()

def pull(path, pool):
    n, tag = FILES[path.name]
    marked = path.with_suffix('.receipt')
    stage = path.with_suffix('.part')
    idx = path.with_suffix('.ranges')
    if path.exists():
        if path.stat().st_size != n:
            raise ValueError(path)
        if marked.exists() and json.loads(marked.read_text())['size'] == n:
            return
        if sha(path.open('rb').read(4096)) != sha(read_part(path.name, 0, 4096)):
            raise ValueError('header mismatch')
        if n > BLOCK:
            raise ValueError('existing file without completion mark')
        marked.write_text(json.dumps(dict(size=n, sha256=sha(path.read_bytes()), etag=tag)))
        return
    start = time.monotonic()
    tasks = [(k,min(k+BLOCK,n)) for k in range(0,n,BLOCK)]
    with stage.open('r+b' if stage.exists() else 'w+b') as f:
        f.truncate(n)
        f.flush()
        fd = f.fileno()
        old = {}
        if idx.exists():
            for line in idx.read_text().splitlines():
                try:
                    i,j,s = line.split()
                    old[(int(i),int(j))]=s
                except ValueError:
                    pass
        def job(task):
            i, j = task
            if task in old and sha(os.pread(fd,j-i,i)) == old[task]:
                return i,j,old[task],False
            for retry in range(9):
                try:
                    raw = read_part(path.name,i,j)
                    if os.pwrite(fd,raw,i) != j-i:
                        raise IOError('short write')
                    return i,j,sha(raw),True
                except Exception as err:
                    print('retry',i,retry,str(err)[:160],flush=True)
                    if retry==8: raise
                    time.sleep(min(80,2**retry * 2)+i%5)
        # Obtain headers and the final block early for schema inspection.
        todo = tasks[:1] + tasks[-1:] + tasks[1:-1] if len(tasks)>1 else tasks
        futures=[pool.submit(job,t) for t in todo]
        count=0
        got={}
        with idx.open('a') as manifest:
            for z in cf.as_completed(futures):
                i,j,s,new=z.result()
                got[i]=s
                if new:
                    count+=j-i
                    print(i,j,s,file=manifest,flush=True)
                if len(got)<=5 or len(got)%16==0 or len(got)==len(tasks):
                    print(path.name,len(got),len(tasks),round(count/1e6/(time.monotonic()-start),2),'MB/s',time.time(),flush=True)
        os.fsync(fd)
        checksum=hashlib.sha256()
        for i,j in tasks:
            b=os.pread(fd,j-i,i)
            if sha(b)!=got[i]:
                raise IOError('bad stored range')
            checksum.update(b)
    import h5py
    with h5py.File(stage,'r') as f: print(path.name,list(f.keys()),flush=True)
    os.link(stage,path)
    marked.write_text(json.dumps(dict(size=n, etag=tag, sha256=checksum.hexdigest(), verified_ranges=len(tasks))))
    stage.unlink()
    print('completed',path.name,marked.read_text(),flush=True)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('directory',type=Path)
    ap.add_argument('names',nargs='+',choices=list(FILES))
    ap.add_argument('--workers',type=int,default=4)
    args=ap.parse_args()
    args.directory.mkdir(parents=True,exist_ok=True)
    assert 1<=args.workers<=10
    with cf.ThreadPoolExecutor(args.workers) as pool:
        for name in args.names:
            with (args.directory/(name+'.lock')).open('a') as lock:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                pull(args.directory/name,pool)
if __name__=='__main__':
    main()
