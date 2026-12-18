"""One frozen frame per trajectory, fetched by validated HTTP ranges.

python -B -m ident.public_grid --out DATA_DIR --tasks CFD --workers 8

PDEBench DOI 10.18419/DARUS-2986. Fixed 2D random periodic M=1,
eta=zeta=0.01, pressure frame 10 of 21. This official file contains
training trajectories. The three disjoint folds here are a new protocol.
No estimates, input masks or normalizations are fitted by this script.
Range validation and local SHA-256 pins do not verify a whole remote file.
"""
from __future__ import annotations

import argparse
import concurrent.futures as futures
import hashlib
import io
import json
import os
from pathlib import Path
import threading
import time

import numpy as np
import requests


PARTS = ('train','val','test')
CFD = 'https://darus.uni-stuttgart.de/api/access/datafile/164690'
SIZE = 55050245208
_CACHE = threading.local()


def _sha(b):
    return hashlib.sha256(b).hexdigest()


def _save(p,b):
    tmp = p.with_suffix(p.suffix+'.part')
    tmp.write_bytes(b)
    os.replace(tmp,p)


def _range(url,start,size,total,path,expected=None):
    pin = path.with_suffix('.sha256')
    if path.is_file() and pin.is_file():
        raw = path.read_bytes()
        if len(raw)==size and _sha(raw)==pin.read_text() and (not expected or _sha(raw)==expected):
            return raw
    if not hasattr(_CACHE,'http'):
        _CACHE.http = requests.Session()
    end = start+size-1
    for attempt in range(6):
        try:
            headers = {'Range':f'bytes={start}-{end}','Accept-Encoding':'identity'}
            with _CACHE.http.get(url,headers=headers,timeout=(12,40),stream=True) as r:
                if r.status_code!=206 or r.headers.get('Content-Range')!=f'bytes {start}-{end}/{total}':
                    raise ValueError(f'invalid range response HTTP {r.status_code} {url}')
                raw = r.raw.read(size+1)
            if len(raw)!=size or (expected and _sha(raw)!=expected):
                raise ValueError('truncated or changed range')
            _save(path,raw)
            _save(pin,_sha(raw).encode())
            return raw
        except (OSError,ValueError,requests.RequestException) as exc:
            if attempt==5:
                raise
            print('retry',path.name,type(exc).__name__,attempt+1,flush=True)
            time.sleep(min(24,2**attempt))
    raise RuntimeError('unreachable')


def _cfd(folder,counts):
    headers = [(0,65536,'0191ae43826552d77d6a5d7adfb966b7ac116a322f74956508c1b219438b9c64'),
               (41287682560,4096,'d76e17d893fb29dd49b27f2fd87a9f62f20252b245eb4d12519cb5f7655b764f')]
    for offset,size,digest in headers:
        _range(CFD,offset,size,SIZE,folder/f'meta-{offset}.bin',digest)
    source = dict(url=CFD,bytes=SIZE,doi='10.18419/DARUS-2986',field='pressure',frame=10,
                  layout=[10000,21,128,128],offset=13762562048,md5_full_file='21969082d0e9524bcc4708e216148e60',
                  header_pins=headers,protocol='salted disjoint subset of official training file')
    # Fixed order independent of fields and requested sample counts.
    ids = sorted(range(10000),key=lambda i:_sha(f'grid-v1|CFD|{i}'.encode()))
    jobs = {}
    for split,first,n in zip(PARTS,(0,768,896),counts):
        jobs[split] = [(CFD,SIZE,13762562048+(21*i+10)*65536,(128,128),f'CFD-{i:05d}')
                       for i in ids[first:first+n]]
    return source,jobs


class _Header(io.BytesIO):
    """HDF5 superblock and compact group index with a virtual end-of-file."""
    def __init__(self,raw,total):
        super().__init__(raw)
        self.total=total

    def seek(self,offset,whence=0):
        if whence==2:
            return super().seek(self.total+offset)
        return super().seek(offset,whence)


WELL = {
    'Acoustic':('acoustic_scattering_inclusions','c17cd1d16fd351594ccea628e575650b404c4a91',
                'pressure',50,(256,256)),
    'RB':('rayleigh_benard','10e143ebedae8a9b1c699b95d5b1eb8feaae09b5',
          'buoyancy',100,(512,128)),
}


def _well(task,folder,counts,host,workers):
    import h5py
    repo,rev,field,frame,shape = WELL[task]
    tasks = {}
    preflight = {}
    for split,sub,n in zip(PARTS,('train','valid','test'),counts):
        if task=='Acoustic':
            ids={'train':range(8),'val':range(32,36),'test':range(36,40)}[split]
            stems=[f'{repo}_chunk_{i}' for i in ids]
            total,rows=8111783936,100
        else:
            stems=[f'{repo}_Rayleigh_1e{ra}_Prandtl_{pr}' for ra in range(6,11)
                   for pr in ('1e-1','2e-1','5e-1','1','2','5','10')]
            total,rows=(8405385216,40) if split=='train' else (1082130432,5)
        order=sorted(((k,i) for k in stems for i in range(rows)),
                     key=lambda item:_sha(f'grid-v1|{task}|{sub}|{item}'.encode()))[:n]
        tasks[split]=[]
        for name,i in order:
            key=f'{task}-{sub}-{name}-{i:03d}'
            path=f'data/{sub}/{name}.hdf5'
            url=f'https://{host}/datasets/polymathic-ai/{repo}/resolve/{rev}/{path}'
            preflight[url]=(total,rows,f'{sub}-{name}')
            tasks[split].append((url,total,i,key))
    def header(url):
        total,count,name=preflight[url]
        raw=_range(url,0,65536,total,folder/(name+'.header'))
        with h5py.File(_Header(raw,total),'r') as h:
            dataset=h['t0_fields/'+field]
            if (dataset.dtype!=np.dtype('<f4') or dataset.chunks is not None or
                    dataset.shape[0]!=count or dataset.shape[1]<=frame or
                    dataset.shape[2:]!=shape or dataset.id.get_offset() is None):
                raise ValueError('unexpected HDF5 layout '+url)
            return dict(bytes=total,header_sha256=_sha(raw),shape=list(dataset.shape),
                        offset=int(dataset.id.get_offset()))
    with futures.ThreadPoolExecutor(workers) as pool:
        files = dict(zip(preflight,pool.map(header,preflight)))
    jobs={}
    for split,items in tasks.items():
        jobs[split]=[]
        for url,total,i,key in items:
            meta=files[url]
            offset=meta['offset']+(i*meta['shape'][1]+frame)*shape[0]*shape[1]*4
            jobs[split].append((url,total,offset,shape,key))
    return dict(repository='https://huggingface.co/datasets/polymathic-ai/'+repo,
                revision=rev,field='t0_fields/'+field,frame=frame,files=files,
                protocol='salted trajectories per official split, one fixed index per trajectory'),jobs


def _compile(task,out,workers,counts,host):
    folder = out/('raw_'+task)
    folder.mkdir(parents=True,exist_ok=True)
    source,jobs = _cfd(folder,counts) if task=='CFD' else _well(task,folder,counts,host,workers)
    meta = dict(task=task,source=source,splits={},checksum_scope='selected byte ranges, not entire archive')
    seen=set()
    for split in PARTS:
        def get(job):
            url,total,offset,shape,key = job
            raw = _range(url,offset,4*shape[0]*shape[1],total,folder/(key+'.bin'))
            return np.frombuffer(raw,dtype='<f4').reshape(shape),key,_sha(raw)
        results = []
        with futures.ThreadPoolExecutor(workers) as pool:
            for i,sample in enumerate(pool.map(get,jobs[split]),1):
                results.append(sample)
                if i%32==0:
                    print(task,split,i,len(jobs[split]),flush=True)
        field,groups,pins = zip(*results)
        if seen.intersection(groups) or len(set(groups))!=len(groups):
            raise ValueError('reused trajectory')
        seen.update(groups)
        p = out/f'{task}.{split}.npz'
        tmp = p.with_suffix('.part')
        with tmp.open('wb') as f:
            np.savez(f,field=np.stack(field),group=np.asarray(groups,dtype=str))
        os.replace(tmp,p)
        meta['splits'][split] = dict(count=len(groups),sha256=_sha(p.read_bytes()),
                                      ranges_sha256=dict(zip(groups,pins)))
        print(task,split,'saved',len(groups),flush=True)
    _save(out/(task+'.source.json'),(json.dumps(meta,indent=2,sort_keys=True)+'\n').encode())


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--tasks',nargs='+',choices=('CFD','Acoustic','RB'),default=['CFD'])
    p.add_argument('--workers',type=int,default=8)
    p.add_argument('--counts',nargs=3,type=int)
    p.add_argument('--host',choices=('huggingface.co','hf-mirror.com'),default='huggingface.co')
    args=p.parse_args()
    if not 1<=args.workers<=32:
        p.error('workers must be in 1..32')
    for task in args.tasks:
        counts = args.counts or ((768,128,256) if task=='CFD' else (256,64,128))
        if any(not 1<=n<=cap for n,cap in zip(counts,(768,128,175 if task=='RB' else 256))):
            p.error('counts out of range')
        _compile(task,args.out,args.workers,counts,args.host)


if __name__=='__main__':
    main()
