"""Fetch only pinned original public files. No dataset conversion or training."""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import time
import base64
import requests

OLBC = {'EL':'elasticity-circlehollow-m1','PO':'poisson-square-bc4'}
OLFILES = [('EL',18377539,'train',21478490184,'d3344c49f799a5b32a63a12eec194dcc'),
           ('EL',18377539,'test',650886184,'b734acce2c7f2a295750f5380ff988e6'),
           ('PO',18377501,'train',15821319648,'541e6410fbb221cbbab53874d9224809'),
           ('PO',18377501,'test',479444944,'4a5d07a4b2ec946bd0c3a698085c92a2')]
CYFILES = [('meta.json',883,'vkZ0skGzAGF8mW1H1lfCvw=='),
           ('train.tfrecord',13645805387,'BGzyIrSmYyybN2RSLs6YCw=='),
           ('valid.tfrecord',1363987289,'Ci9fWREtaut/tC75dNrKTQ=='),
           ('test.tfrecord',1355376404,'Z2Hn+Ncp4ZXXvqvN/vHWnw==')]


def sources(tasks):
    for task,record,part,size,pin in OLFILES:
        if task in tasks:
            yield (task,OLBC[task]+'/'+part+'.nc',
                   f'https://zenodo.org/records/{record}/files/{part}.nc?download=1',size,pin)
    if 'CY' in tasks:
        for name,size,pin in CYFILES:
            rel='cylinder_flow/'+name
            yield 'CY',rel,'https://storage.googleapis.com/dm-meshgraphnets/'+rel,size,base64.b64decode(pin).hex()


def verified(path,size,pin):
    if path.stat().st_size!=size:
        raise ValueError(f'unexpected file length: {path}')
    sha,md5=hashlib.sha256(),hashlib.md5()
    with path.open('rb') as stream:
        for b in iter(lambda:stream.read(4<<20),b''):
            sha.update(b)
            md5.update(b)
    if md5.hexdigest()!=pin:
        raise ValueError(f'MD5 mismatch: {path}')
    return sha.hexdigest()


def fetch(raw,item,download=True):
    task,rel,url,size,pin=item
    target=raw/rel
    if target.is_file() or not download:
        return rel,verified(target,size,pin)
    target.parent.mkdir(parents=True,exist_ok=True)
    tmp=target.with_suffix(target.suffix+'.part')
    if tmp.is_symlink() or target.is_symlink():
        raise ValueError('refusing symbolic links')
    with requests.Session() as session,tmp.open('ab') as out:
        while out.tell()<size:
            for retry in range(7):
                start=out.tell()
                if start>=size:
                    break
                try:
                    headers={'Accept-Encoding':'identity'}
                    if start:
                        headers['Range']=f'bytes={start}-'
                    with session.get(url,stream=True,timeout=(15,100),headers=headers) as response:
                        response.raise_for_status()
                        if response.status_code==206:
                            if response.headers.get('Content-Range')!=f'bytes {start}-{size-1}/{size}':
                                raise ValueError('wrong response range for '+rel)
                        elif response.status_code!=200 or start:
                            raise ValueError('server refused resume for '+rel)
                        if int(response.headers.get('Content-Length',size-start))!=size-start:
                            raise ValueError('wrong declared length for '+rel)
                        for b in response.iter_content(1<<20):
                            if out.tell()+len(b)>size:
                                raise ValueError('oversized response for '+rel)
                            out.write(b)
                            if out.tell()//(512<<20)!=(out.tell()-len(b))//(512<<20):
                                print(rel,out.tell(),size,flush=True)
                    if out.tell()==start:
                        raise requests.ConnectionError('empty response')
                    break
                except requests.RequestException:
                    if retry==6:
                        raise
                    time.sleep(min(30,2**retry))
    digest=verified(tmp,size,pin)
    tmp.rename(target)
    print('verified',rel,digest,flush=True)
    return rel,digest


def acquire(raw,tasks,workers=2,download=True,air=None):
    def one(item):
        return fetch(raw,item,download)
    items=list(sources(tasks))
    if 'AR' in tasks:
        from zero423.fetch_air import MANIFEST_HASH,fetch as get_zip,unpack,sha
        dest=air or raw/'Dataset'
        if not dest.exists() and download:
            if dest.name!='Dataset':
                raise ValueError('AirfRANS download destination must end in Dataset')
            dest.parent.mkdir(parents=True,exist_ok=True)
            archive=dest.parent/'Dataset.zip'
            get_zip(archive)
            unpack(archive)
        if sha(dest/'manifest.json')!=MANIFEST_HASH:
            raise ValueError('AirfRANS manifest mismatch')
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return dict(pool.map(one,items))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--raw',type=Path,required=True)
    p.add_argument('--tasks',nargs='+',choices=['AR','CY','EL','PO'],default=['CY','EL','PO'])
    p.add_argument('--air',type=Path)
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--offline',action='store_true')
    a=p.parse_args()
    print(acquire(a.raw,a.tasks,a.workers,not a.offline,a.air))
