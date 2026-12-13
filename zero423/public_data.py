"""Prepare the official MIMONet and RPB data. Never execute archive contents."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import concurrent.futures
import io
import struct
import tempfile
import time
import zipfile
import zlib
import numpy as np

# Archive length, exact central directory size (incl. EOCD), SHA256 of this byte
# range and full-file MD5 from the Zenodo records. CRC checks apply to every
# selected member. The two validation modes are never labeled interchangeably.
RECORD={
    'mimo':(21986357,'MIMONet.zip',3742184910,4242354,'7e33b5c2b4beed8185eb6d8361701ee0f574cb62c84fd11f9b9ff248ef7b08f1','8431dd237ee0214cca06f0a96758d150'),
    'rpb':(10406879,'data.zip',2379635051,4186,'91006d3953ce992cc5a3111bcfb12775d34b32a092825c7858347ce1a26ad2b0','268a51a9c90f4ee01cd0c1495664ec25'),
}
LFILES=('LDC/data/share/coords.npy','LDC/data/training/train_branch_input.npy',
        'LDC/data/training/train_target.npy','LDC/data/test/test_branch_input.npy','LDC/data/test/test_target.npy')
HFILES=('HeatExchanger/data/share/trunk.npz','HeatExchanger/data/branch.npz','HeatExchanger/data/target.npy')
RPB={'RP':('PoissonData_64x64',1024,1024,256),'RW':('WaveData_64x64',1024,1024,256),
     'RN':('NavierStokes_64x64',750,768,128),'RD':('Darcy_64x64',256,256,128)}
TASKS=('LDC','HX','LDN','HXN','LR','LC',*RPB)

def names(task,ood):
    if task in RPB:
        stem=RPB[task][0]
        shift='NavierStokes_128x128' if task=='RN' else stem
        return ['data/'+stem+'_IN.h5']+(['data/'+shift+'_OUT.h5'] if ood else [])
    return HFILES if task.startswith('HX') else LFILES

def digest(p,algorithm='sha256'):
    h=hashlib.new(algorithm)
    with p.open('rb') as f:
        for d in iter(lambda:f.read(2**20),b''):h.update(d)
    return h.hexdigest()

def get_range(folder,kind,lo,hi):
    import requests
    rec,name,size,*_=RECORD[kind]
    if not 0<=lo<hi<=size: raise ValueError("invalid range")
    target=folder/f'{lo}-{hi}'
    if target.exists() and target.stat().st_size==hi-lo:return target
    endpoints=[f'https://zenodo.org/api/records/{rec}/files/{name}/content',
               f'https://zenodo.org/records/{rec}/files/{name}?download=1']
    for attempt in range(6):
        try:
            headers={'Range':f'bytes={lo}-{hi-1}','Accept-Encoding':'identity'}
            with requests.get(endpoints[attempt%2],headers=headers,stream=True,timeout=(25,150)) as r:
                if r.status_code!=206 or r.headers.get('Content-Range')!=f'bytes {lo}-{hi-1}/{size}':
                    raise ValueError(f"bad range response {r.status_code}")
                with tempfile.TemporaryDirectory(dir=folder) as temp:
                    tmp=Path(temp)/'bytes'
                    with tmp.open('wb') as f:
                        for d in r.iter_content(2**18):f.write(d)
                    if tmp.stat().st_size!=hi-lo:raise ValueError("truncated range response")
                    os.replace(tmp,target)
            print('range',kind,lo,hi,flush=True)
            return target
        except (OSError,requests.RequestException,ValueError) as exc:
            print('retry',kind,lo,hi,attempt+1,type(exc).__name__,flush=True)
            if attempt==5:raise
            time.sleep(min(60,3*2**attempt))

def manifest(folder,kind):
    _,_,size,tail,sha,_=RECORD[kind]
    central=get_range(folder,kind,size-tail,size)
    if digest(central)!=sha: raise ValueError('Central directory digest mismatch')
    with zipfile.ZipFile(io.BytesIO(central.read_bytes())) as z:
        return {m.filename:(size-tail+m.header_offset,m) for m in z.infolist()}

def chunks(name,off,compressed_size,total):
    """Request bounded independent ranges including the local member header."""
    end=min(total,off+compressed_size+350)
    k=2**24
    if name in (LFILES[2],HFILES[2]):k=2**22
    if name=='data/PoissonData_64x64_IN.h5':k=2**23
    while off<end:
        yield off,min(end,off+k)
        off+=k
        k=2**24

def check_member(path,member):
    if path.stat().st_size!=member.file_size:raise ValueError(f'Wrong file size {path}')
    crc=0
    with path.open('rb') as f:
        for d in iter(lambda:f.read(2**20),b''):crc=zlib.crc32(d,crc)
    if crc!=member.CRC:raise ValueError(f'Bad file CRC {path}')

def unpack(path,member,parts):
    if member.compress_type!=zipfile.ZIP_DEFLATED:raise ValueError('expected deflate')
    state=zlib.decompressobj(-15)
    left=member.compress_size
    with tempfile.TemporaryDirectory(dir=path.parent) as temp:
        tmp=Path(temp)/'payload'
        with tmp.open('wb') as out:
            for j,part in enumerate(parts):
                with part.open('rb') as f:
                    if j==0:
                        h=f.read(30)
                        n,e=struct.unpack_from('<HH',h,26)
                        if h[:4]!=b'PK\x03\x04' or f.read(n)!=member.filename.encode() or n+e+30>350:
                            raise ValueError('Bad local header')
                        f.seek(e,1)
                    while left:
                        d=f.read(min(2**18,left))
                        if not d:break
                        left-=len(d)
                        out.write(state.decompress(d))
                        if out.tell()>member.file_size:raise ValueError('Oversized member')
            out.write(state.flush())
        if left or not state.eof:raise ValueError('Truncated payload')
        check_member(tmp,member)
        os.replace(tmp,path)

def prepare(raw,kind,wanted,archive,workers):
    """Whitelist only exact data member names, never extract code or serialized models."""
    import shutil
    _,_,size,_,_,md5=RECORD[kind]
    folder=raw/(kind+'-slices')
    folder.mkdir(parents=True,exist_ok=True)
    if archive and (archive.stat().st_size!=size or digest(archive,'md5')!=md5):
        raise ValueError('Unverified full archive')
    index=manifest(folder,kind) if not archive else None
    with concurrent.futures.ThreadPoolExecutor(workers) as pool:
        for name in wanted:
            if name not in {n for t in TASKS for n in names(t,True)}:raise ValueError('member not authorized')
            target=raw/'members'/name
            target.parent.mkdir(parents=True,exist_ok=True)
            if archive:
                with zipfile.ZipFile(archive) as z:
                    member=z.getinfo(name)
                    if not target.exists():
                        with tempfile.TemporaryDirectory(dir=target.parent) as temp:
                            tmp=Path(temp)/'payload'
                            with z.open(member) as f, tmp.open('wb') as out:shutil.copyfileobj(f,out,2**20)
                            check_member(tmp,member)
                            os.replace(tmp,target)
                    else:check_member(target,member)
            else:
                offset,member=index[name]
                if target.exists():
                    check_member(target,member)
                else:
                    args=list(chunks(name,offset,member.compress_size,size))
                    parts=list(pool.map(lambda ab:get_range(folder,kind,*ab),args))
                    unpack(target,member,parts)
            print("verified",name,flush=True)

def normalized(coord):
    coord = np.asarray(coord, dtype=np.float64)
    if coord.ndim != 2 or coord.shape[1] != 2 or not np.isfinite(coord).all() or np.any(np.ptp(coord, axis=0) == 0):
        raise ValueError("Invalid sensor coordinates")
    return ((coord-coord.min(axis=0))/np.ptp(coord,axis=0)).astype('f4')

def sensors(q, count=42, seed=13001):
    """Deterministic farthest-point sampling, excluding the central 20% bounding-box area."""
    outside = np.max(np.abs(q - .5),axis=1) > np.sqrt(.2)/2
    candidates=np.flatnonzero(outside & (np.max(np.abs(q-.5),axis=1)<.49))
    if len(candidates)<count: raise ValueError("insufficient support")
    pts=q[candidates]
    first=int(np.random.default_rng(seed).integers(len(pts)))
    ids=[]
    dist=np.full(len(pts), np.inf)
    for _ in range(count):
        ids.append(first)
        np.minimum(dist,np.square(pts-pts[first]).sum(-1),out=dist)
        dist[first]=-1
        first=int(dist.argmax())
    return candidates[ids],np.flatnonzero(~outside)

def tokens(w,conditions=None):
    """Drive or profile grid, with two global conditions repeated for HX."""
    w=np.asarray(w,dtype='f4')
    x=np.empty((*w.shape,3 if conditions is None else 5),dtype='f4')
    x[:,:,0]=np.linspace(0,1,w.shape[1],dtype='f4')
    x[:,:,1]=0.
    x[:,:,2]=w
    if conditions is not None:
        x[:,:,3:]=conditions[:,None,:]
    return x

def emit(folder,split,x,q,y,group):
    folder.mkdir(parents=True,exist_ok=True)
    if x.ndim!=3 or y.ndim!=3 or len(group)!=len(x) or len(x)!=len(y):
        raise ValueError("invalid case dimensions")
    if q.shape not in ((y.shape[1],2),(*y.shape[:2],2)) or not all(np.isfinite(v).all() for v in (x,q,y)):
        raise ValueError("invalid queries or nonfinite values")
    if not ((q>=0)&(q<=1)).all() or len(set(group))!=len(group): raise ValueError("invalid labels")
    path=folder/(split+'.npz')
    tmp=folder/(split+'.tmp')
    with tmp.open('xb') as fp:
        np.savez(fp,x=x.astype('f4',copy=False),q=q.astype('f4',copy=False),
                 y=y.astype('f4',copy=False),group=np.asarray(group,dtype=str))
    os.replace(tmp,path)
    print(path, x.shape,q.shape,y.shape,flush=True)
    return dict(x=x.shape,q=q.shape,y=y.shape,groups=len(group),labels=len(y)*y.shape[1],sha256=digest(path))

def write_mimo(out,task,split,x,coords,labels,ids,prefix):
    hx=task in ('HX','HXN')
    q=normalized(coords)
    if q.shape[0]!=(3977 if hx else 4225): raise ValueError('unexpected mesh')
    source,core=sensors(q,40 if hx else (168 if task=='LC' else 42))
    points=None
    if task not in ('LDN','HXN'):
        points=core if split=='test' else source
        if task=='LR' and split!='test':
            eligible=np.setdiff1d(np.flatnonzero(np.max(np.abs(q-.5),axis=1)<.49),core)
            points=np.stack([np.random.default_rng(732101+int(i)).choice(eligible,42,replace=False) for i in ids])
    if points is None: points=np.arange(len(q))
    y=labels[np.asarray(ids)[:,None],points]
    if hx: y=y[...,[1,3,4,5]]
    if y.shape[-1]!=(4 if hx else 3): raise ValueError('unexpected channel count')
    return emit(out/task,split,x[ids],q[points],y,[f"{prefix}-{i}" for i in ids])

def mimo(source,task,out):
    paths=[source/n for n in names(task,False)]
    hx=task.startswith('HX')
    if hx:
        with np.load(paths[0],allow_pickle=False) as data: coords=data['trunk']
        with np.load(paths[1],allow_pickle=False) as data: x=tokens(data['branch2'],data['branch1'])
        y=np.load(paths[2],mmap_mode='r',allow_pickle=False)
        if x.shape!=(1546,100,5) or y.shape!=(1546,3977,7):raise ValueError('HX source shape')
        ranges=[('train',x,y,np.arange(1082),'hx'),('val',x,y,np.arange(1082,1236),'hx'),
                ('test',x,y,np.arange(1236,1546),'hx')]
    else:
        coords,b,y,t,yt=[np.load(p,mmap_mode='r',allow_pickle=False) for p in paths]
        if (b.shape,y.shape,t.shape,yt.shape)!=((3949,90),(3949,4225,3),(988,90),(988,4225,3)):
            raise ValueError('LDC source shape')
        # sklearn KFold(5, shuffle=True, random_state=12345), first fold.
        ids=np.random.RandomState(12345).permutation(3949)
        x=tokens(b)
        ranges=[('train',x,y,np.sort(ids[790:]),'ldc-dev'),('val',x,y,np.sort(ids[:790]),'ldc-dev'),
                ('test',tokens(t),yt,np.arange(len(t)),'ldc-test')]
    result={}
    for split,x,y,ids,prefix in ranges:
        result[split]=write_mimo(out,task,split,x,coords,y,ids,prefix)
    return result

def read_field(group,key,task):
    v=np.asarray(group[key],dtype='f4').squeeze()
    if task=='RN' and v.shape==(128,128):
        # Spectral restriction, matching the original CNO IN/OUT convention.
        k=np.fft.fftfreq(128,d=1/128)
        ids=np.flatnonzero((k>=-32)&(k<32))
        coeff=np.fft.fft2(v,norm='forward')
        v=np.fft.ifft2(coeff[np.ix_(ids,ids)],norm='forward').real
    if v.size!=64*64:raise ValueError(f'bad {task} shape {v.shape}')
    return v.reshape(-1)

def unique_darcy_ids(source_file):
    """Deduplicate the XC support/context bank by the inference-visible input alone.

    Test rows have absolute priority, followed by validation then training.
    No output field enters this decision. Fail if the official tests themselves
    contain identical input fields, since their analysis would require clustering.
    """
    import h5py
    seen={}
    skipped={}
    with h5py.File(source_file,'r') as f:
        for lo,hi in [(384,512),(256,384),(0,256)]:
            for i in range(lo,hi):
                a=read_field(f['sample_'+str(i)],'input','RD').astype('<f4',copy=False)
                stamp=hashlib.sha256(a.tobytes()).hexdigest()
                if stamp in seen:
                    if lo==384:raise ValueError("Repeated official Darcy test inputs")
                    skipped[i]=seen[stamp]
                else:seen[stamp]=i
    return skipped

def rpb(source,task,out,ood):
    import h5py
    _,n,start,test=RPB[task]
    files=names(task,ood)
    s=np.linspace(0,1,64,dtype='f4')
    q=np.stack(np.meshgrid(s,s,indexing='ij'),axis=-1).reshape(-1,2)
    suffix='_t_5' if task=='RW' else ''
    prefix='sample_' if task=='RD' else 'Sample_'
    blocks=[('train',0,n,0),('val',start,128,0),('test',start+128,test,0)]
    if ood:blocks.append(('ood',start+128 if task=='RN' else 0,test,1))
    splits={}
    skipped=unique_darcy_ids(source/files[0]) if task=='RD' else {}
    for split,first,count,which in blocks:
        ids=[i for i in range(first,first+count) if which or i not in skipped]
        count=len(ids)
        x=np.empty((count,4096,3),dtype='f4')
        x[:,:,:2]=q
        y=np.empty((count,4096,1),dtype='f4')
        with h5py.File(source/files[which],'r') as f:
            for i,idx in enumerate(ids):
                key=prefix+str(idx)+suffix
                group=f[key]
                x[i,:,2]=read_field(group,'input',task)
                y[i,:,0]=read_field(group,'output',task)
        groups=[f"{task}-{which}-{i}" for i in ids]
        splits[split]=emit(out/task,split,x,q,y,groups)
    return splits,skipped

def publish(raw,out,task,archive=None,ood=False):
    target=out/task
    if target.exists():raise FileExistsError(f'Will not overwrite {target}')
    out.mkdir(parents=True,exist_ok=True)
    kind='rpb' if task in RPB else 'mimo'
    source=raw/'members'
    files={name:digest(source/name) for name in names(task,ood)}
    rec,_,_,_,tail,md5=RECORD[kind]
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        folder=Path(tmp)/task
        if task in RPB:
            splits,skipped=rpb(source,task,Path(tmp),ood)
        else:
            splits=mimo(source,task,Path(tmp))
        protocol='RPB original raw field units' if task in RPB else (
            'native label coverage' if task in ('LDN','HXN') else
            'sparse supervision; central square hole (20% bounding-box area) scored')
        data=dict(task=task,source=f'https://zenodo.org/records/{rec}',source_sha256=files,
                  verified_archive_md5=md5 if archive else None,verified_directory_sha256=None if archive else tail,
                  compiler_sha256=digest(Path(__file__)),splits=splits,protocol=protocol,smoke_only=False)
        if task in RPB:
            data.update(ood_included=bool(ood),coord='ij inclusive [0,1]',
                        grid=[64,64],loader_reference='CNO2d_classic/Problems/CNOBenchmarks.py@6e765198aa02b56352e0a3437104b9d9e337176e')
            if task=='RD':
                data.update(protocol='XC Darcy context. Official ID test preserved. Input-only deduplication of training and validation.',
                            duplicate_input_map={str(k):v for k,v in skipped.items()},
                            duplicate_policy='raw input float32 SHA256; preserve test, then validation, then training; no test output use',
                            official_counts_before_filter=[256,128,128])
        else:
            data.update(token_order='s,0,heatflux,scalar1,scalar2' if task.startswith('HX') else 'time,0,velocity',
                        source_channels=[1,3,4,5] if task.startswith('HX') else [0,1,2])
        (folder/'provenance.json').write_text(json.dumps(data,indent=2,allow_nan=False)+'\n',encoding='utf8')
        folder.rename(target)
    print('published',target,flush=True)

def cache_ready(raw,task,ood):
    """Detect complete cached members, without opening a connection or loading labels."""
    kind='rpb' if task in RPB else 'mimo'
    folder=raw/(kind+'-slices')
    _,_,size,tail,_,_=RECORD[kind]
    if not (folder/f'{size-tail}-{size}').is_file():return False
    index=manifest(folder,kind)
    for name in names(task,ood):
        if (raw/'members'/name).exists():continue
        off,m=index[name]
        for lo,hi in chunks(name,off,m.compress_size,size):
            path=folder/f'{lo}-{hi}'
            if not path.exists() or path.stat().st_size!=hi-lo:return False
    return True

def validate_published(path,task,ood):
    report=json.loads((path/'provenance.json').read_text('utf8'))
    if report['task']!=task or report.get('smoke_only',True):raise ValueError(f'Unexpected dataset {path}')
    if task=='RD' and 'duplicate_input_map' not in report:
        raise ValueError('Old RD with overlapping support/test inputs. Prepare a new output root.')
    for name in ['train','val','test']+(['ood'] if task in RPB and ood else []):
        if digest(path/(name+'.npz'))!=report['splits'][name]['sha256']:
            raise ValueError('Changed output '+str(path))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('tasks',nargs='+',choices=TASKS)
    p.add_argument('--raw',required=True,type=Path)
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--mimo-zip',type=Path,help='Verified full local MIMONet.zip instead of HTTPS')
    p.add_argument('--rpb-zip',type=Path,help='Verified full local RPB data.zip instead of HTTPS')
    p.add_argument('--workers',type=int,choices=range(1,5),default=2)
    p.add_argument('--ood',action='store_true',help='Also prepare RPB out-of-distribution partitions')
    p.add_argument('--download-only',action='store_true')
    p.add_argument('--wait-cache-minutes',type=float,default=0.,
                   help='Let a separate downloader finish first. Compile as shards arrive and resume missing ranges at timeout.')
    a=p.parse_args()
    if a.wait_cache_minutes<0 or not np.isfinite(a.wait_cache_minutes):p.error("invalid timeout")
    if a.wait_cache_minutes and (a.download_only or a.rpb_zip or a.mimo_zip):p.error("wait-cache is for remote ranges and conversion only")
    tasks=list(dict.fromkeys(a.tasks))
    if not a.download_only:
        for task in tasks.copy():
            if (a.out/task).exists():
                validate_published(a.out/task,task,a.ood)
                print('verified existing output',task,flush=True)
                tasks.remove(task)
    deadline=time.monotonic()+60*a.wait_cache_minutes
    while tasks and time.monotonic()<deadline:
        for task in tasks.copy():
            if not cache_ready(a.raw,task,a.ood):continue
            kind='rpb' if task in RPB else 'mimo'
            prepare(a.raw,kind,names(task,a.ood),None,a.workers)
            publish(a.raw,a.out,task,None,a.ood)
            tasks.remove(task)
        if tasks:
            print('awaiting',','.join(tasks),flush=True)
            time.sleep(min(20,max(0,deadline-time.monotonic())))
    for kind,archive in [('mimo',a.mimo_zip),('rpb',a.rpb_zip)]:
        selected=[t for t in tasks if (t in RPB)==(kind=='rpb')]
        if not selected:continue
        if not a.download_only:
            for t in selected:
                if (a.out/t).exists():raise FileExistsError(f'{a.out/t} exists; supply a separate output folder')
        wanted=dict.fromkeys(n for task in selected for n in names(task,a.ood))
        prepare(a.raw,kind,wanted,archive,a.workers)
        if not a.download_only:
            for task in selected:publish(a.raw,a.out,task,archive,a.ood)

if __name__=='__main__':main()
