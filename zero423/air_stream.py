"""Build transport-only batches from a growing official AirfRANS ZIP.

Run beside zero423/{other_data.py,fetch_air.py} or set PYTHONPATH to zero423.
The writer does not make network requests. It consumes an existing Dataset.zip
or its growing .part file with the pinned upstream index. Never train from the
private raw cache. Materialize the regular sparse/full views before fitting.
"""
import argparse,hashlib,io,json,os,shutil,tempfile,time,zipfile
from pathlib import Path
import numpy as np
import other_data as d
import fetch_air as a

BATCH=5
SUFFIX=('_internal.vtu','_aerofoil.vtp')
FORMAT=1

def log(*items):
    print(time.strftime('%Y-%m-%d %H:%M:%S'),*items,flush=True)

def sha(data):
    return hashlib.sha256(data).hexdigest()

def source_header(source,db):
    raw=(db/'manifest.json').read_bytes()
    d.require(sha(raw)==a.MANIFEST_HASH,'split manifest')
    if (db/'source-tail.dat').is_file():
        tail=(db/'source-tail.dat').read_bytes()[-(a.SIZE-a.START):]
    else:
        with source.open('rb') as f:
            f.seek(a.START)
            tail=f.read()
    d.require(sha(tail)==a.DIRECTORY_HASH,'directory hash')
    with zipfile.ZipFile(io.BytesIO(tail)) as z:
        entries=z.infolist()
        d.require(len(entries)==len(set(z.namelist()))==4002,'bad archive inventory')
        d.require(sum(i.file_size for i in entries)==a.EXPANDED,'bad expanded size')
        for info in entries:a.safe_member(info)
        names=[i.filename.split('/')[1] for i in entries if i.filename.endswith('_internal.vtu')]
        m=json.loads(raw)
        d.require(len(names)==1000 and set(names)==set(m['full_train']+m['full_test']),'bad archive cases')
    return raw,tail,names

def write_once(path,b):
    if path.exists():
        d.require(path.read_bytes()==b,'unexpected existing '+path.name)
        return
    with tempfile.TemporaryDirectory(dir=path.parent) as td:
        temp=Path(td)/'part'
        temp.write_bytes(b)
        temp.rename(path)

class IndexedPrefix:
    """Expose only complete bytes on disk plus the authenticated central directory."""
    def __init__(self,root,tail):
        self.tail=tail
        self.root=root
        self.pos=0
    def tell(self):return self.pos
    def seekable(self):return True
    def seek(self,offset,whence=os.SEEK_SET):
        self.pos=(0,self.pos,a.SIZE)[whence]+offset
        d.require(0<=self.pos<=a.SIZE,'unexpected ZIP offset')
        return self.pos
    def path(self):
        return self.root if self.root.is_file() else self.root.with_suffix('.zip.part')
    def available(self):
        try:
            with self.path().open('rb') as f:return f.seek(0,os.SEEK_END)
        except FileNotFoundError:return 0
    def read(self,n=-1):
        end=min(a.SIZE,self.pos+n) if n>=0 else a.SIZE
        if self.pos>=a.START:
            result=self.tail[self.pos-a.START:end-a.START]
        else:
            d.require(end<=a.START,'bad member boundary')
            with self.path().open('rb') as f:
                f.seek(self.pos)
                result=f.read(end-self.pos)
            d.require(len(result)==end-self.pos,'waiting for ZIP')
        self.pos=end
        return result

def sample(raw,name):
    x,q,y,w,core,wall,geo=d.air_mesh(raw,name,'AF','train')
    vol,surf=[raw/name/(name+e) for e in SUFFIX]
    p=np.asarray(d.vtk_array(d.air_piece(vol),'Points','Points')[:,:2],dtype=float)
    idx=d.source_nodes(p,wall)
    s=d.air_piece(surf)
    taps,rows,k=d.wall_tokens(np.asarray(d.vtk_array(s,'Points','Points')[:,:2],float),
             np.asarray(d.vtk_array(s,'PointData','Normals')[:,:2],float),d.air_case(name)[1],True)
    taps[rows,8]=d.vtk_array(s,'PointData','p')[k]
    d.require(np.array_equal(taps[:,:7],x[:,:7]),'inconsistent geometry')
    d.require(np.isfinite(taps).all() and not (wall[idx]|core[idx]).any(),'invalid taps or sparse labels')
    d.require(len(q)==d.air_count(vol) and core.any(),'bad interior')
    return dict(x=taps,q=q.astype('f4'),y=y.astype('f4'),weight=w.astype('f4'),
                core=core,wall=wall,sparse=idx.astype('i4'))

def select(data,task,part):
    x=data['x'].copy()
    if task in ('AR0','AF'):x[:,7:]=0
    if task=='AF': sel=slice(None)
    elif part=='test':sel=~data['wall']
    else:sel=data['sparse']
    return (x,*(data[k][sel] for k in ('q','y','weight','core','wall')))

def verify(raw,name,data):
    for task in ('AR','AR0','AA','AG','AF'):
        for part in ('train','test'):
            ref=d.air_mesh(raw,name,task,part)
            for i,got in enumerate(select(data,task,part)):
                expected=np.asarray(ref[i],dtype=got.dtype)
                d.require(np.array_equal(got,expected),f'{task}/{part}/{i} mismatch')
    log('passed all views',name)

def pack_batch(z,folder,path,names,test):
    rows=[]
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        tmp=Path(temp)
        file=tmp/'part'
        with zipfile.ZipFile(file,'w',compression=zipfile.ZIP_STORED) as out:
            for name in names:
                case=tmp/name
                case.mkdir()
                files={}
                for e in SUFFIX:
                    inner=name+'/'+name+e
                    body=z.read('Dataset/'+inner)
                    files[inner]=sha(body)
                    (tmp/inner).write_bytes(body)
                    del body
                data=sample(tmp,name)
                if test:verify(tmp,name,data)
                blob=io.BytesIO()
                np.savez_compressed(blob,**data)
                out.writestr(name+'.npz',blob.getvalue())
                rows.append(dict(name=name,count=len(data['q']),source=files))
                for e in SUFFIX:(case/(name+e)).unlink()
            out.writestr('cases.json',json.dumps(rows,sort_keys=True))
        d.require(not path.exists(),'do not replace completed batches')
        file.rename(path)
    return rows

def get_index(path,expected):
    with zipfile.ZipFile(path) as z:
        raw=z.read('cases.json')
        rows=json.loads(raw)
        d.require([i['name'] for i in rows]==expected,'wrong case order')
        d.require(len(z.namelist())==len(expected)+1,'batch members')
        for row in rows:
            d.require(0<row['count']<1000000,'bad count')
            d.require(set(row['source'])=={row['name']+'/'+row['name']+e for e in SUFFIX},'wrong sources')
    return rows

def pack(args):
    cache=args.cache
    cache.mkdir(parents=True,exist_ok=True)
    raw,tail,names=source_header(args.source,args.index)
    write_once(cache/'manifest.json',raw)
    write_once(cache/'source-tail.dat',tail)
    f=IndexedPrefix(args.source,tail)
    done=[]
    with zipfile.ZipFile(f) as z:
        for offset in range(0,len(names),BATCH):
            if args.limit and offset>=args.limit:return
            subset=names[offset:offset+BATCH]
            end=max(z.getinfo(f'Dataset/{n}/{n}{ext}')._end_offset for n in subset for ext in SUFFIX)
            path=cache/f'cases-{offset:04d}.zip'
            sig=path.with_suffix('.sha256')
            if path.exists():
                rows=get_index(path,subset)
                d.require(not sig.exists() or sig.read_text().strip()==d.digest(path),'bad cached pack')
            else:
                while f.available()<end or shutil.disk_usage(cache).free<5_000_000_000:
                    if not args.watch:
                        log('pending',offset,end,'available',f.available())
                        return
                    time.sleep(20)
                rows=pack_batch(z,cache,path,subset,args.test)
            digest=d.digest(path)
            write_once(sig,(digest+'\n').encode('ascii'))
            done.append(dict(file=path.name,sha256=digest))
            log('ready',offset+len(rows),path.name,path.stat().st_size)
    while not args.source.exists():
        if not args.watch:return
        time.sleep(20)
    d.require(args.source.stat().st_size==a.SIZE,'unexpected source size')
    with args.source.open('rb') as v:
        v.seek(a.START)
        d.require(sha(v.read())==a.DIRECTORY_HASH,'downloaded archive index')
    with zipfile.ZipFile(args.source) as z:
        d.require(z.read('Dataset/manifest.json')==raw,'final manifest mismatch')
    summary=dict(version=FORMAT,archive_sha256=a.sha(args.source),directory_sha256=a.DIRECTORY_HASH,
                 converter_sha256=d.digest(__file__),compiler_sha256=d.digest(d.__file__),batches=done)
    write_once(cache/'complete.json',(json.dumps(summary,sort_keys=True,indent=2)+'\n').encode('utf8'))
    log('finished',len(names),'cases')

def read_batch(path,name):
    with zipfile.ZipFile(path) as z:
        file=name+'.npz'
        d.require(z.getinfo(file).file_size<50_000_000,'oversized batch member')
        with np.load(io.BytesIO(z.read(file)),allow_pickle=False) as blob:
            return {k:blob[k] for k in ('x','q','y','weight','wall','core','sparse')}

def emit(view,names,task,part,index):
    view.mkdir()
    n=len(names)
    x=np.empty((n,240,9),dtype='f4')
    sparse=part!='test' and task!='AF'
    k=256 if sparse else max(index[name][1]['count'] for name in names)
    d.require(shutil.disk_usage(view).free>31*n*k+1_000_000_000,'insufficient space to materialize '+task+'/'+part)
    specs={'q':(2,),'y':(4,),'weight':(),'mask':(),'wall':(),'core':()}
    bank={key:np.lib.format.open_memmap(view/(key+'.npy'),mode='w+',
                   dtype=bool if key in ('mask','wall','core') else 'f4',shape=(n,k,*tail))
          for key,tail in specs.items()}
    geometry=[]
    for i,name in enumerate(names):
        data=read_batch(index[name][0],name)
        d.require(len(data['q'])==index[name][1]['count'] and data['x'].shape==(240,9),'case shape')
        x[i],q,y,w,core,wall=select(data,task,part)
        if sparse:d.require(len(q)==256 and not (core|wall).any(),'sparse labels')
        if part=='test':d.require(core.any(),'empty core')
        d.require(all(np.isfinite(a).all() for a in (x[i],q,y,w)),'nonfinite cache')
        geometry.append(d.air_case(name)[0])
        for key,values in (('q',q),('y',y),('weight',w),('mask',True),('wall',wall),('core',core)):
            bank[key][i,:len(q)]=values
            bank[key][i,len(q):]=0
        if (i+1)%100==0:log(task,part,i+1,n)
    group=np.array(geometry if task=='AG' else names)
    for key,v in (('x',x),('group',group),('geometry',geometry),('case',names)):
        np.save(view/(key+'.npy'),np.asarray(v),allow_pickle=False)
    count=int(bank['mask'].sum())
    del bank
    if part=='test' and task in ('AR','AG','AA'):
        without=x.copy()
        without[:,:,7:]=0.
        np.savez(view.parent/'view_NoTaps.npz',x=without,group=group)
    return dict(x=x.shape,q=(n,k,2),y=(n,k,4),labels=count,groups=len(set(group)),
                sha256={p.name:d.digest(p) for p in sorted(view.glob('*.npy'))})

def materialize(args):
    cache=args.cache
    summary=json.loads((cache/'complete.json').read_text())
    raw,tail,names=source_header(None,cache)
    d.require(summary['version']==FORMAT and summary['directory_sha256']==a.DIRECTORY_HASH,'wrong cache schema')
    batches=summary['batches']
    d.require(len(batches)==len(names)//BATCH,'incomplete cache')
    index={}
    hashes={}
    for offset in range(0,len(names),BATCH):
        path=cache/f'cases-{offset:04d}.zip'
        b=batches[offset//BATCH]
        d.require(b['file']==path.name and d.digest(path)==b['sha256'],'bad pack '+path.name)
        for row in get_index(path,names[offset:offset+BATCH]):
            index[row['name']]=(path,row)
            hashes.update(row['source'])
    for task in args.tasks:
        out=args.out/task
        if out.exists():
            meta=json.loads((out/'provenance.json').read_text())
            d.require(meta['task']==task and meta.get('input_sha256')==hashes,'unexpected existing task')
            for part,info in meta['splits'].items():
                for file,h in info['sha256'].items():
                    d.require(d.digest(out/part/file)==h,'changed '+file)
            for file,h in meta['views'].items():
                d.require(d.digest(out/file)==h,'changed '+file)
            log('existing validated',task)
            continue
        parts=d.air_partition(json.loads(raw),task)
        d.require(len(index)==sum(map(len,parts.values()))==1000,'incomplete views')
        def writer(folder):
            report={part:emit(folder/part,members,task,part,index) for part,members in parts.items()}
            return dict(splits=report,manifest_sha256=a.MANIFEST_HASH,
                input_sha256=hashes,views={p.name:d.digest(p) for p in folder.glob('view_*.npz')},
                source_labels='All nodes' if task=='AF' else '256 outside central region',
                scope='Geometry-token adaptation with official splits except AG. AF uses all node targets but compressed geometry inputs.',
                columns=['x','y','wall','inflow_u','inflow_v','normal_x','normal_y','tap','pressure'],
                targets=['velocity_x','velocity_y','pressure_over_density','turbulent_kinematic_viscosity'],
                cache_certificate=d.digest(cache/'complete.json'),cache_builder_sha256=summary['converter_sha256'],
                stream_converter_sha256=d.digest(__file__),archive_sha256=summary['archive_sha256'])
        d.publish(args.out,task,writer)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='action',required=True)
    s=sub.add_parser('pack')
    s.add_argument('--cache',type=Path,required=True)
    s.add_argument('--source',type=Path,required=True,help='Path to final Dataset.zip, accepts a .zip.part sibling')
    s.add_argument('--index',type=Path,required=True,help='Folder with pinned manifest.json and source-tail.dat')
    s.add_argument('--watch',action='store_true')
    s.add_argument('--test',action='store_true',help='Compare new packed cases to all upstream compiler views')
    s.add_argument('--limit',type=int,default=0,help='Test only, stop after N cases')
    t=sub.add_parser('materialize')
    t.add_argument('--cache',type=Path,required=True)
    t.add_argument('--out',type=Path,required=True)
    t.add_argument('--tasks',choices=list(d.AIR_TASKS),nargs='+',default=['AR','AR0','AA','AG','AF'])
    args=p.parse_args()
    if args.action=='pack':pack(args)
    else:materialize(args)

if __name__=='__main__':main()
