"""Run from the deployment root with PYTHONPATH=deps:src. No GPU or credentials used."""
from __future__ import annotations
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import zipfile
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import scipy
from scipy.spatial import cKDTree, Delaunay
import requests
from atlas import public, public_fetch
from zero423 import fetch_air

AIR_SHA="6b301d75dee77fc6c7de6e551c44332be4acc84e30b253e9c60cfa756f6c96db"
LOCAL=threading.local()


def check(task):
    print(task, "Python",sys.version.split()[0],"numpy",np.__version__,"scipy",scipy.__version__,
          "requests",requests.__version__,flush=True)
    x=np.array([[.1,.1],[.9,.1],[.8,.9],[.2,.8]])
    if Delaunay(x).simplices.shape!=(2,3) or cKDTree(x).query(x)[0].max()>1.e-9:
        raise ValueError("invalid SciPy spatial runtime")
    if task in ('EL','PO'):
        import h5py
        print("h5py",h5py.__version__,h5py.version.hdf5_version,flush=True)
        with h5py.File(io.BytesIO(),'w') as h:
            d=h.create_dataset('x',shape=(1,),dtype=h5py.vlen_dtype(np.dtype('f8')))
            d[0]=np.arange(3,dtype='f8')
            if len(d[0])!=3:
                raise ValueError("h5py vlen problem")
    if task=='CY':
        from atlas.public_cache import cylinder
        from importlib.metadata import version
        print('google-crc32c',version('google-crc32c'),cylinder.crc.implementation,flush=True)
        if cylinder.crc.extend(0,b'123456789')!=0xe3069283:
            raise ValueError('CRC32C mismatch')


def links(task):
    if task=='AR':
        return [('Dataset.zip',fetch_air.URL,fetch_air.SIZE)]
    return [(name,url,n) for _,name,url,n,_ in public_fetch.sources([task])]


def chunk(url,total,lo,hi,attempts=7):
    if not hasattr(LOCAL,'client'):
        LOCAL.client=requests.Session()
    headers={'Accept-Encoding':'identity','Range':f'bytes={lo}-{hi}'}
    for i in range(attempts):
        try:
            with LOCAL.client.get(url,headers=headers,stream=True,timeout=(12,80)) as r:
                r.raise_for_status()
                if (r.status_code!=206 or not r.url.startswith('https://') or
                        r.headers.get('Content-Range')!=f'bytes {lo}-{hi}/{total}'):
                    raise ValueError(f'range mismatch HTTP {r.status_code}, {r.headers.get("Content-Range")}')
                data=r.content
                if len(data)!=hi-lo+1:
                    raise requests.ConnectionError('short read')
                return data
        except requests.RequestException as exc:
            if i+1==attempts:
                raise
            print('retry',lo,i+1,type(exc).__name__,flush=True)
            time.sleep(min(45,2**i))


def get_file(path,url,total,workers,block):
    # Ordered append-only writes. If a worker dies only the missing tail is fetched.
    path.parent.mkdir(parents=True,exist_ok=True)
    part=path.with_name(path.name+'.part')
    if path.is_symlink() or part.is_symlink():
        raise ValueError("unexpected symlink")
    if path.is_file():
        if path.stat().st_size!=total:
            raise ValueError("wrong prior length")
        return
    with part.open('ab') as out:
        start=out.tell()
        if start>total:
            raise ValueError('oversize partial')
        begin=time.monotonic()
        jobs={}
        nxt=start
        print('download',path.name,'resume',start,'of',total,flush=True)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            try:
                for lo in range(start,total,block):
                    while len(jobs)<workers+1 and nxt<total:
                        jobs[nxt]=pool.submit(chunk,url,total,nxt,min(nxt+block,total)-1)
                        nxt+=block
                    data=jobs.pop(lo).result()
                    if shutil.disk_usage(path.parent).free<len(data)+350_000_000:
                        raise OSError('insufficient free disk')
                    out.write(data)
                    out.flush()
                    pos=out.tell()
                    if lo==start or pos//(256<<20)!=lo//(256<<20) or pos==total:
                        rate=(pos-start)/max(time.monotonic()-begin,.0001)
                        print(path.name,pos,total,round(rate/1.e6,2),'MB/s',flush=True)
            except BaseException:
                for future in jobs.values():
                    future.cancel()
                raise
        if out.tell()!=total:
            raise ValueError('short download')
    part.rename(path)


class LazyAir:
    """Path adapter for atlas.public.air: only two VTK members live on disk at once."""
    def __init__(self,archive,private):
        self.archive=archive
        self.private=private
        self.previous=None
        self.manifest=private/'manifest.json'
        self.manifest.write_bytes(archive.read('Dataset/manifest.json'))
        if fetch_air.sha(self.manifest)!=fetch_air.MANIFEST_HASH:
            raise ValueError('manifest digest')
    def exists(self):
        return self.manifest.exists()
    def __truediv__(self,key):
        if key=='manifest.json':
            return self.manifest
        if not fetch_air.CASE.fullmatch(key):
            raise ValueError('unknown case name')
        if self.previous!=key:
            if self.previous is not None:
                self.scratch.cleanup()
            self.scratch=tempfile.TemporaryDirectory(dir=self.private)
            self.previous=key
            for suffix in ('_aerofoil.vtp','_internal.vtu'):
                filename=key+suffix
                entry=self.archive.getinfo('Dataset/'+key+'/'+filename)
                fetch_air.safe_member(entry)
                (Path(self.scratch.name)/filename).write_bytes(self.archive.read(entry))
        return Path(self.scratch.name)


def room(raw,task):
    required=2_500_000_000 if task=='AR' else 900_000_000
    for name,_,size in links(task):
        path=raw/name
        part=path.with_name(path.name+'.part')
        have=path.stat().st_size if path.exists() else part.stat().st_size if part.exists() else 0
        required+=max(size-have,0)
    free=shutil.disk_usage(raw).free
    print(task,'free',free,'required',required,flush=True)
    if free<required:
        raise OSError('not enough free space for '+task)


def cleanup(raw,task,report):
    for name,_,_ in links(task):
        f=raw/name
        if not f.exists():
            continue
        if f.is_symlink() or not f.resolve().is_relative_to(raw.resolve()):
            raise ValueError('refusing unexpected scratch path')
        expected=AIR_SHA if task=='AR' else report['raw_sha256'][name]
        if fetch_air.sha(f)!=expected:
            raise ValueError('refusing to remove modified scratch file')
        f.unlink()
        print('released verified raw',name,flush=True)


def build(task,root,workers):
    data=root/'data'
    dest=data/task
    raw=root/'cloud-scratch'/task
    if raw.is_symlink() or raw.parent.is_symlink():
        raise ValueError('private staging folder required')
    raw.mkdir(parents=True,exist_ok=True)
    if task=='CY':
        subprocess.run([sys.executable,'-u','-m','atlas.public_cache.cylinder','--root',str(data),
                        '--raw',str(raw),'--workers',str(workers)],check=True)
        return
    if not dest.exists():
        room(raw,task)
        args=SimpleNamespace(root=data,raw=raw,air=None,download=False,workers=workers,verify_only=False)
        for name,url,n in links(task):
            get_file(raw/name,url,n,workers if task=='AR' else min(workers,3),
                     (8 if task=='AR' else 32)<<20)
        if task=='AR':
            path=raw/'Dataset.zip'
            if fetch_air.sha(path)!=AIR_SHA:
                raise ValueError('official ZIP sha256 mismatch vs prior archive')
            with zipfile.ZipFile(path) as z,tempfile.TemporaryDirectory(dir=raw) as tmp:
                if len(z.infolist())!=4002 or len(set(z.namelist()))!=4002:
                    raise ValueError('invalid ZIP inventory')
                args.air=LazyAir(z,Path(tmp))
                public.compile_task(args,task)
        else:
            public.compile_task(args,task)
    print('verified',task,public.verify(dest),flush=True)
    report=json.loads((dest/'provenance.json').read_text(encoding='utf8'))
    cleanup(raw,task,report)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('tasks',nargs='+',choices=['AR','CY','EL','PO'])
    p.add_argument('--workers',type=int,default=6)
    g=p.add_mutually_exclusive_group()
    g.add_argument('--probe',action='store_true')
    g.add_argument('--check',action='store_true')
    args=p.parse_args()
    if not 1<=args.workers<=12:
        p.error('choose 1 to 12 workers')
    failed=[]
    for task in args.tasks:
        try:
            check(task)
            if args.probe:
                for name,url,total in links(task):
                    print('range',name,chunk(url,total,0,31,1)[:8].hex(),flush=True)
            elif not args.check:
                build(task,Path.cwd(),args.workers)
        except Exception:
            failed.append(task)
            traceback.print_exc()
    if failed:
        raise SystemExit('failed: '+','.join(failed))


if __name__=='__main__':
    main()
