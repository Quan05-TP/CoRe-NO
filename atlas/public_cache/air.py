"""Reuse zero423's preverified volume cache; range-fetch only wall pressure data."""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path
import struct
import tempfile
import threading
import time
import zipfile
import zlib
import requests
import numpy as np
from zero423 import fetch_air as a, other_data as z
from ..public import Writer,verify
from ..public_prior import air_candidates

_CERT='5fefd557aad585dac3ce546648d9168aec77999e3e23582de1e5d45a98725f0b'
_THREAD=threading.local()


def inventory(cache):
    if (z.digest(cache/'complete.json')!=_CERT or
            z.digest(cache/'manifest.json')!=a.MANIFEST_HASH or
            z.digest(cache/'source-tail.dat')!=a.DIRECTORY_HASH):
        raise ValueError('require original zero423 AirfRANS streaming index')
    with zipfile.ZipFile(cache/'source-tail.dat') as archive:
        items={i.filename.split('/')[1]:i for i in archive.infolist()
               if i.filename.endswith('_aerofoil.vtp')}
    if len(items)!=1000:
        raise ValueError('missing surface members')
    return items


def member(payload,info):
    if payload[:4]!=b'PK\x03\x04' or info.compress_type!=8 or info.flag_bits:
        raise ValueError('unexpected zip local header')
    n,m=struct.unpack_from('<HH',payload,26)
    if payload[30:30+n]!=info.filename.encode('ascii'):
        raise ValueError('unexpected archive entry')
    data=zlib.decompress(payload[30+n+m:30+n+m+info.compress_size],-15)
    validate(data,info)
    return data


def validate(data,info):
    if len(data)!=info.file_size or zlib.crc32(data)!=info.CRC:
        raise ValueError('corrupt surface: '+info.filename)


def download(info):
    offset=info.header_offset+a.START
    end=min(offset+info.compress_size+512,a.START-1)
    if not hasattr(_THREAD,'session'):
        _THREAD.session=requests.Session()
    for retry in range(5):
        try:
            headers={'Range':f'bytes={offset}-{end}','Accept-Encoding':'identity'}
            with _THREAD.session.get(a.URL,stream=True,timeout=(12,45),headers=headers) as r:
                r.raise_for_status()
                if r.status_code!=206 or r.headers.get('Content-Range')!=f'bytes {offset}-{end}/{a.SIZE}':
                    raise ValueError('wrong response range')
                return member(r.content,info)
        except requests.RequestException:
            if retry==4:
                raise
            time.sleep(1+2**retry)


def collect(items,root,workers,fetch):
    root.mkdir(parents=True,exist_ok=True)
    def one(name):
        path=root/(name+'.vtp')
        if not path.exists() and fetch:
            data=download(items[name])
            with tempfile.TemporaryDirectory(dir=root) as tmp:
                where=Path(tmp)/'surface'
                where.write_bytes(data)
                where.rename(path)
        validate(path.read_bytes(),items[name])
        return path
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i,path in enumerate(pool.map(one,items),1):
            if i%50==0:
                print('verified AirfRANS surfaces',i,flush=True)


def cached(cache,splits):
    summary=json.loads((cache/'complete.json').read_text(encoding='utf8'))
    index={}
    for batch in summary['batches']:
        path=cache/batch['file']
        if z.digest(path)!=batch['sha256']:
            raise ValueError('air cache hash mismatch')
        with zipfile.ZipFile(path) as archive:
            for row in json.loads(archive.read('cases.json')):
                index[row['name']]=(path,row['source'])
    for part,names in splits.items():
        for i,name in enumerate(names):
            path,source=index[name]
            with zipfile.ZipFile(path) as archive:
                with np.load(io.BytesIO(archive.read(name+'.npz')),allow_pickle=False) as f:
                    idx=(f['core']&~f['wall']) if part=='test' else f['sparse']
                    if part!='test' and (f['core'][idx]|f['wall'][idx]).any():
                        raise ValueError('blind region violation')
                    yield part,i,name,source,f['x'],f['q'][idx],f['y'][idx],f['weight'][idx]


def materialized(legacy,splits):
    ar=legacy/'AR'
    report=json.loads((ar/'provenance.json').read_text(encoding='utf8'))
    if report['task']!='AR' or report['manifest_sha256']!=a.MANIFEST_HASH:
        raise ValueError('wrong AR split')
    for part,names in splits.items():
        arrays={}
        for name,pin in report['splits'][part]['sha256'].items():
            if name not in ('x.npy','q.npy','y.npy','weight.npy','wall.npy','core.npy','mask.npy','case.npy'):
                continue
            if z.digest(ar/part/name)!=pin:
                raise ValueError('compiled AR hash mismatch')
            arrays[name[:-4]]=np.load(ar/part/name,mmap_mode='r',allow_pickle=False)
        if names!=arrays['case'].tolist():
            raise ValueError('AR case order')
        for i,name in enumerate(names):
            idx=arrays['mask'][i]&~arrays['wall'][i]&(arrays['core'][i]==(part=='test'))
            yield (part,i,name,report['input_sha256'],arrays['x'][i],arrays['q'][i,idx],
                   arrays['y'][i,idx],arrays['weight'][i,idx])


def pack_taps(items,surfaces,target):
    names=sorted(items)
    xy,pressure,digests=[],[],[]
    for name in names:
        path=surfaces/(name+'.vtp')
        surface=z.air_piece(path)
        p=z.vtk_array(surface,'Points','Points')[:,:2].astype(float)
        normal=z.vtk_array(surface,'PointData','Normals')[:,:2].astype(float)
        x,idx,taps=z.wall_tokens(p,normal,z.air_case(name)[1],True)
        x[idx,8]=z.vtk_array(surface,'PointData','p').reshape(-1)[taps]
        sx,sy=air_candidates(path,x)
        xy.append(sx)
        pressure.append(sy)
        digests.append(z.digest(path))
    with target.open('xb') as f:
        np.savez_compressed(f,names=names,xy=np.array(xy,'f4'),pressure=np.array(pressure,'f4'),
                            surface_sha256=digests)
    print('taps SHA-256',z.digest(target),flush=True)


def compile_from_cache(cache,legacy,surfaces,root,taps=None):
    dest=root/'AR'
    if dest.exists():
        return verify(dest)
    root.mkdir(parents=True,exist_ok=True)
    splits=z.air_partition(json.loads((cache/'manifest.json').read_text(encoding='utf8')),'AR')
    candidates={}
    if taps:
        with np.load(taps,allow_pickle=False) as f:
            candidates={k:(sx,sy,pin) for k,sx,sy,pin in
                        zip(f['names'],f['xy'],f['pressure'],f['surface_sha256'])}
        if len(candidates)!=1000:
            raise ValueError('tap bundle incomplete')
    stream=materialized(legacy,splits) if legacy else cached(cache,splits)
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        staging=Path(tmp)/'AR'
        writer=Writer(staging,'AR')
        sources={}
        for part,i,name,source,x,q,y,w in stream:
            if taps:
                sx,sy,wall_sha=candidates[name]
                if (not np.array_equal(sx[::2],x[x[:,7]==1,:2]) or
                        not np.array_equal(sy[::2,0],x[x[:,7]==1,8])):
                    raise ValueError('old pressure taps disagree')
            else:
                wall=surfaces/(name+'.vtp')
                wall_sha=z.digest(wall)
                sx,sy=air_candidates(wall,x)
            if source[name+'/'+name+'_aerofoil.vtp']!=wall_sha:
                raise ValueError('surface SHA mismatch vs original cache')
            if part!='test' and len(q)!=256:
                raise ValueError('wrong AR source count')
            sources[name]=[wall_sha,source[name+'/'+name+'_internal.vtu']]
            x=x[:,:8].copy()
            x[:,7]=0
            idx=np.arange(len(q))
            if part=='val':
                gap=np.maximum(np.abs(q*np.array([8.,4.])-[3.5,2.])-[1.,.3],0)
                idx=np.argsort((gap**2).sum(1))[:64]
            writer.emit(part,f'{i:04d}',group=name,x=x,sx=sx,sy=sy,q=q[idx],y=y[idx],
                        w=w[idx],geometry=z.air_case(name)[0])
            if i%100==0:
                print(part,i,flush=True)
        counts=writer.finish(dict(cache_certificate=_CERT,surface_compiler_sha256=z.digest(__file__),
                                sources=sources,manifest_sha256=a.MANIFEST_HASH,sensor_count=32,
                                taps_sha256=z.digest(taps) if taps else None,
                                main='original 16 even taps',test='area-weighted nonwall core'))
        staging.rename(dest)
        return counts


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--surfaces',type=Path)
    p.add_argument('--taps',type=Path)
    p.add_argument('--pack-taps',type=Path)
    p.add_argument('--root',type=Path)
    p.add_argument('--legacy',type=Path)
    p.add_argument('--download',action='store_true')
    p.add_argument('--fetch-only',action='store_true')
    p.add_argument('--workers',type=int,default=4)
    args=p.parse_args()
    if not (args.root or args.fetch_only):
        p.error('need --root to compile')
    items=inventory(args.cache)
    if not args.taps:
        if not args.surfaces:
            p.error('supply --surfaces or --taps')
        collect(items,args.surfaces,args.workers,args.download)
        if args.pack_taps:
            pack_taps(items,args.surfaces,args.pack_taps)
    if not args.fetch_only:
        print(compile_from_cache(args.cache,args.legacy,args.surfaces,args.root,args.taps))


if __name__=='__main__':
    main()
