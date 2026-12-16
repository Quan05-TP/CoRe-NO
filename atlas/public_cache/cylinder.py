"""Resume Google Cloud Storage byte ranges into sparse CY views, no full raw copy."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor
import requests
from ..public_fetch import fetch,sources
from ..public_cy import cylinder_cases,records
import io
import base64
import google_crc32c as crc
from ..public import Writer,verify,compiler_hash

THREAD=threading.local()
BLOCK=4<<20


def ensure(path,required=0):
    if shutil.disk_usage(path).free<6_100_000_000+required:
        raise RuntimeError('less than six GB spare after allocation')


def piece(url,n,start):
    if not hasattr(THREAD,'client'):
        THREAD.client=requests.Session()
    end=min(start+BLOCK,n)-1
    headers={'Range':f'bytes={start}-{end}','Accept-Encoding':'identity'}
    for attempt in range(10):
        try:
            with THREAD.client.get(url,headers=headers,stream=True,timeout=(15,90)) as r:
                r.raise_for_status()
                if r.status_code!=206 or r.headers.get('Content-Range')!=f'bytes {start}-{end}/{n}':
                    raise ValueError('unexpected response range')
                b=r.content
                if len(b)==end-start+1:
                    return b
                raise requests.ConnectionError('short range')
        except requests.RequestException:
            if attempt==9:
                raise
            time.sleep(min(45,2**attempt))


CRC={'train':'qKdHTg==','valid':'jVKRQQ==','test':'7ILKWw=='}


class StagedWriter(Writer):
    def __init__(self,path):
        self.path,self.task=path,'CY'
        self.groups={p:set() for p in ('train','val','test')}
        self.hashes={p:{} for p in self.groups}
        for p in self.groups:
            (path/p).mkdir(parents=True,exist_ok=True)


def checked(raw):
    # Each TFRecord contains masked CRC32C fields for length and payload.
    for data,expected in ((raw[:8],raw[8:12]),(raw[12:-4],raw[-4:])):
        v=crc.value(data)
        masked=(((v>>15)|(v<<17))+0xa282ead8)&0xffffffff
        if masked!=int.from_bytes(expected,'little'):
            raise ValueError('TFRecord CRC32C mismatch')
    class One:
        def open(self,mode):
            return io.BytesIO(raw)
    return next(records(One()))


def write_json(path,record):
    tmp=path.with_suffix('.next')
    tmp.write_text(json.dumps(record,sort_keys=True),encoding='utf8')
    tmp.replace(path)


def block(path,url,n,start):
    ensure(path.parent,BLOCK)
    if not path.exists():
        data=piece(url,n,start)
        tmp=path.with_suffix('.next')
        tmp.write_bytes(data)
        tmp.replace(path)
    if path.stat().st_size!=min(BLOCK,n-start):
        raise ValueError('invalid cached block size')
    return path


def restore(w,part,state):
    idx=pos=checksum=0
    while (state/f'{idx:04d}.json').exists():
        entry=json.loads((state/f'{idx:04d}.json').read_text(encoding='utf8'))
        group=entry['group']
        if any(group in g for g in w.groups.values()):
            raise ValueError('duplicate trajectory')
        w.groups[part].add(group)
        for j in range(16):
            name=f'{idx:04d}-{j:02d}.npz'
            path=w.path/part/name
            if hashlib.sha256(path.read_bytes()).hexdigest()!=entry['samples'][name]:
                raise ValueError('modified staged sample')
            w.hashes[part][name]=entry['samples'][name]
        idx+=1
        pos=entry['next']
        checksum=entry['crc']
    return idx,pos,checksum


def convert(w,raw,item,workers):
    _,relative,url,n,pin=item
    key=Path(relative).stem
    part='val' if key=='valid' else key
    cache=raw/'cylinder_flow'/(key+'.blocks')
    state=raw/'cylinder_flow'/(key+'.state')
    cache.mkdir(exist_ok=True)
    state.mkdir(exist_ok=True)
    idx,pos,checksum=restore(w,part,state)
    begin=time.monotonic()
    origin=pos
    print(part,'continuing at',idx,pos,flush=True)
    md5=hashlib.md5() if pos==0 else None
    sha=hashlib.sha256() if pos==0 else None
    def path(i):
        return cache/f'{i}.bin'
    start=n if pos==n else pos//BLOCK*BLOCK
    for old in range(0,start,BLOCK):
        path(old).unlink(missing_ok=True)
    buffer=b''
    oldest=start
    with ThreadPoolExecutor(max_workers=workers) as pool:
        jobs={}
        next_block=start
        try:
            for offset in range(start,n,BLOCK):
                while next_block<n and len(jobs)<workers*2:
                    jobs[next_block]=pool.submit(block,path(next_block),url,n,next_block)
                    next_block+=BLOCK
                data=jobs.pop(offset).result().read_bytes()
                buffer+=data[max(0,pos-offset):]
                while len(buffer)>=12:
                    size=int.from_bytes(buffer[:8],'little')+16
                    if not 1_000_000<size<100_000_000:
                        raise ValueError('bad TFRecord size')
                    if len(buffer)<size:
                        break
                    record,buffer=buffer[:size],buffer[size:]
                    d=checked(record)
                    checksum=crc.extend(checksum,record)
                    if md5 is not None:
                        md5.update(record)
                        sha.update(record)
                    ensure(raw,8<<20)
                    stamps={}
                    for name,case in cylinder_cases(d,part,idx):
                        # Rebuild only uncommitted files left by a crash.
                        filename=name+'.npz'
                        orphan=w.path/part/filename
                        if filename in w.hashes[part]:
                            raise ValueError('duplicate record')
                        orphan.unlink(missing_ok=True)
                        w.emit(part,name,**case)
                        stamps[filename]=w.hashes[part][filename]
                    pos+=size
                    write_json(state/f'{idx:04d}.json',dict(next=pos,crc=checksum,samples=stamps,
                               group=case['group'],record_sha256=hashlib.sha256(record).hexdigest()))
                    idx+=1
                    while oldest+BLOCK<=pos:
                        path(oldest).unlink(missing_ok=True)
                        oldest+=BLOCK
                    if idx%10==0 or idx<6:
                        speed=(pos-origin)/max(.001,time.monotonic()-begin)/1e6
                        print(part,idx,pos,'rate MB/s',round(speed,2),flush=True)
        except BaseException:
            for future in jobs.values():
                future.cancel()
            raise
    if pos!=n or buffer or idx!=(1000 if part=='train' else 100):
        raise ValueError('incomplete CY stream')
    actual=base64.b64encode(checksum.to_bytes(4,'big')).decode()
    if actual!=CRC[key] or (md5 is not None and md5.hexdigest()!=pin):
        raise ValueError('GCS checksum mismatch')
    if n%BLOCK:
        path(n//BLOCK*BLOCK).unlink(missing_ok=True)
    print(part,'GCS CRC32C verified',actual,flush=True)
    return dict(crc32c=actual,sha256=sha.hexdigest() if sha is not None else None)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--raw',type=Path,required=True)
    p.add_argument('--workers',type=int,default=6)
    a=p.parse_args()
    if not 1<=a.workers<=12:
        p.error('workers must be between 1 and 12')
    dest=a.root/'CY'
    if not dest.exists():
        a.raw.mkdir(parents=True,exist_ok=True)
        a.root.mkdir(parents=True,exist_ok=True)
        ensure(a.raw,128<<20)
        ensure(a.root,512<<20)
        marker=a.raw/'cylinder_flow'/'stream.json'
        stamp=dict(destination=str(dest.resolve()),source=compiler_hash())
        items=list(sources(['CY']))
        _,meta=fetch(a.raw,items[0])
        staging=a.root/'.CY-staging'
        if marker.exists():
            previous=json.loads(marker.read_text(encoding='utf8'))
            old=dict(stamp['source'])
            old['public.py']='37daf507533613103f9f9a562bdae38015e8043029db33666cbdf6510179c0a2'
            old['public_cy.py']='6295cd793f38bde2e721d02fa5da493325b248aa35bf1b902d8efb6fd31ef0f8'
            # Prior accepted trajectories are byte-identical. Restore checks
            # their individual hashes, then resumes at the rejected trajectory.
            if previous not in (stamp,dict(stamp,source=old)) or not staging.is_dir():
                raise ValueError('different staging setup')
            if previous!=stamp:
                write_json(marker.with_name('stream-v1.json'),previous)
                write_json(marker,stamp)
        else:
            staging.mkdir()
            write_json(marker,stamp)
        w=StagedWriter(staging)
        info={item[1]:convert(w,a.raw,item,a.workers) for item in items[1:]}
        print(w.finish(dict(metadata_sha256=meta,objects=info,sensor_count=16,history=32,
                            streaming_compiler=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())),
              flush=True)
        staging.rename(dest)
    print('verified CY',verify(dest),flush=True)


if __name__=='__main__':
    main()
