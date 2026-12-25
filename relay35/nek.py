"""Curate the separately preselected BLASTNet thermal stress test."""
import json,time,threading
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import requests
from threadpoolctl import threadpool_limits
from inverse29.sampling import uniform,deposit,saved
from observatory.h15.ranges import sha,write,put,read,npfile
from . import guard

CASES=range(5)
TIME=range(7)
H=(128,256,384,512,640,768,896)
N=2049
Z=1025
SIZE=N*N*Z*4
START=(3550,3550,3150,3050,4020)
STEP=(50,50,50,50,20)
base="https://www.kaggle.com/api/v1/datasets/download/"
source="https://blastnet.github.io/assets/json/roshan2024/"
local=threading.local()


def remote(root,c,t):
    r=t//2
    k=f'canonical-rbc-dns-c{c}r{r}'
    f=root/f'c{c}r{r}.json'
    if not f.exists():
        v=requests.get(source+k+'-info.json',timeout=30)
        v.raise_for_status()
        put(f,v.content)
    m=json.loads(f.read_bytes())
    g=m['global']
    assert g['dataset_id']=="blastnet/"+k and g['Nxyz']==[N,N,Z]
    name="T_id%03d.dat"%t
    a=m['local'][t%2]
    assert a['T filename']=='./data/'+name and a['time']==START[c]+STEP[c]*t
    return base+'blastnet/'+k+'/data%2F'+name,sha(f.read_bytes())


def get(url,off,n,attempts=4):
    if not hasattr(local,'session'):local.session=requests.Session()
    start=4*off
    end=start+4*n-1
    header={'Range':f'bytes={start}-{end}','Accept-Encoding':'identity'}
    for j in range(attempts):
        try:
            with local.session.get(url,stream=True,headers=header,timeout=(10,27))as v:
                if (v.status_code!=206 or
                    v.headers.get('Content-Range')!=f'bytes {start}-{end}/{SIZE}'):
                    raise IOError(f'bad extent, status {v.status_code}')
                raw=v.raw.read(4*n+1)
                if len(raw)!=4*n:raise IOError('short response')
                # The returned URL is temporary. Only the source and
                # byte extents belong in a curator record.
                return raw,v.url
        except Exception as exc:
            if j+1==attempts:
                raise IOError((type(exc).__name__,start,end))from None
            time.sleep(1.5**j)
    raise IOError()


def section(data,k):
    a=np.frombuffer(data,dtype='<f4').reshape(k,Z)
    if (not np.all(np.isfinite(a))or np.max(np.abs(a[:,0]-1.))>1.e-4 or
        np.max(np.abs(a[:,-1]))>1.e-4):
        raise ValueError("Unexpected plate or storage order")
    return a


def plane(x):
    x=x.astype(float)
    return .5*(x[:,1:]+x[:,:-1])


def views(full,volume):
    # x hereafter is the axis held fixed for the vertical sections.
    assert full.shape==(N,Z) and volume.shape==(64,64,Z)
    assert np.array_equal(full[992:1056],volume[32])
    out=[]
    names=[]
    def putview(label,m):
        q=uniform(len(m))@m@uniform(m.shape[1]).T
        assert q.shape==(20,20) and np.isfinite(q).all()
        out.append(q)
        names.append(label)
    section=plane(full)
    for j in range(4):putview(f'V512_{j}',section[512*j:512*(j+1)])
    for h in H:
        for width in (64,32):
            i=(64-width)//2
            putview(f'H{width}_{h}',volume[i:i+width,i:i+width,h])
            putview(f'V{width}_{h}',section[i+992:i+992+width,h-width:h+width])
    assert len(set(names))==len(names)==32
    return names,np.asarray(out,dtype='<f4')

def obtain(root,c,t,workers=5):
    url,pin=remote(root,c,t)
    dest=root/'tiles'/f'{c}_{t}.npz'
    if dest.exists():
        r=read(dest)
        assert str(r['source'])==pin
        return
    # One full vertical cut. Use two independent byte ranges to
    # reduce the likelihood of timing out on a large transfer.
    ref=root/'fragments'/f'{c}_{t}'
    ref.mkdir(exist_ok=True,parents=True)
    def chunk(uri,j,x,y,n):
        offset=(x*N+y)*Z
        file=ref/(str(j)+'.dat')
        if not file.exists():
            a,new=get(uri,offset,n*Z)
            put(file,a)
        else:
            a=file.read_bytes()
            new=uri
        return section(a,n),new,[offset*4,n*Z*4,sha(a)]
    a,uri,ia=chunk(url,'a',1024,0,1024)
    b,uri,ib=chunk(uri,'b',1024,1024,1025)
    full=np.concatenate((a,b))
    def piece(i):
        if i==32:return full[992:1056],None,None
        return chunk(uri,i,992+i,992,64)
    with ThreadPoolExecutor(workers)as e:parts=list(e.map(piece,range(64)))
    block=np.stack([q for q,_,k in parts])
    ext=[ia,ib]+[k for q,_,k in parts if k is not None]
    assert len(ext)==65
    names,cuts=views(full,block)
    npfile(dest,names=names,data=cuts,source=pin,extents=ext,c=c,t=t)


def pack(root,c):
    folder=root/'nek'
    key='Nek'+str(c)
    if saved(folder,key):return
    rec=[]
    sec=[]
    for t in TIME:
        file=root/'tiles'/f'{c}_{t}.npz'
        z=read(file)
        url,pin=remote(root,c,t)
        assert str(z['source'])==pin and int(z['c'])==c and int(z['t'])==t
        if t==0:names=z['names'].tolist()
        assert z['names'].tolist()==names
        sec.append(z['data'])
        rec.append(dict(meta=pin,source=url,extents=z['extents'].tolist(),file=sha(file.read_bytes())))
    a=np.stack(sec,axis=1)
    assert a.shape==(32,7,20,20)
    time=START[c]+STEP[c]*np.arange(7)
    deposit(folder,key,a,[key+'_'+v for v in names],np.tile(time,(32,1)),records=rec,
            Ra=10**(5+c),Pr=.7,author='Samuel and Bode',license='CC BY-NC-SA 4.0')


def run(root,workers=5,cases=CASES):
    mark=time.perf_counter()
    with threadpool_limits(1):
        for c in cases:
            for t in TIME:
                obtain(root,c,t,workers)
                print("plane",c,t,round(time.perf_counter()-mark,1),flush=True)
            pack(root,c)


def check():
    t=np.linspace(1.,0.,1025)
    x=np.tile(t,(2049,1)).astype('<f4')
    z=np.broadcast_to(x[0],(64,64,1025))
    key,a=views(x,z)
    assert len(key)==32 and np.max(abs(a[:4].mean()-0.5))<.00001
    np.testing.assert_allclose(a[4],.875)
    np.testing.assert_allclose(a[5].mean(),.875)
    np.testing.assert_allclose(a[-2],.125)
    assert SIZE==17213444100
