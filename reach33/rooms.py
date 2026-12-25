"""Curator for the frozen room acoustics diagnostic in ROOMS.md."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import io,json,struct,zlib,zipfile
from scipy.signal import firwin
from inverse29 import sampling as S
from observatory.h15.ranges import request,sha,put,write
from aperture32.inventory import digest,read

ZIP="https://zenodo.org/api/records/25231266/files/S32-M441_npy.zip/content"
SIZE=3531516568
BASE="https://zenodo.org/api/records/21618947/files/"
SPA=1022477640
H=269640
CELLS=sorted(set(tuple(map(int,v)) for v in S.SITES[:,:2])|
             {(i,j)for i in range(8,12)for j in range(5,15)})
assert len(CELLS)==108
I,J=np.asarray(CELLS).T
MESH=np.arange(8192,8960,16)
GAPS=dict(Mesh=(5,9),Room=(3,5))


def indices(panel,center):
    time=center[:,None,:,None]+np.array(GAPS[panel])[None,:,None,None]*np.arange(-4,3)
    assert time.shape==(len(center),2,center.shape[1],7)
    return time


def readout(q,panel,time):
    taps,hz=(41,2400)if panel=="Mesh"else (25,5500)
    fir=firwin(taps,hz,window="hann",fs=48000)
    assert np.allclose(fir.sum(),1.)
    assert q.shape[:-1]==(108,len(time))
    assert time.min()>=-8 and time.max()<q.shape[-1]
    # Initial rest before the simulated sound source. No wraparound.
    if time.min()<taps-1:
        assert panel=="Room"
        pad=taps-1-int(time.min())
        q=np.pad(q,((0,0),(0,0),(pad,0)))
        time=time+pad
    # Exact causal finite convolution. Keep memory bounded even for
    # all 32 loudspeaker positions and two 48-window clocks.
    v=np.zeros((len(time),2,time.shape[2],7,20,20),dtype="f4")
    for j,t in enumerate(time):
        a=q[:,j,t[...,None]-np.arange(taps)]@fir
        v[j,:,:,:,I,J]=a
    assert np.isfinite(v).all()
    return v.reshape(-1,7,20,20)


def table(key,panel,cut):
    times=indices(panel,cut)
    ids=[f"{key}_{i}_{g}_{j}"for i in range(len(times))
         for g in GAPS[panel] for j in range(times.shape[2])]
    return times,ids


def zipped():
    n=122880
    z=request(ZIP,SIZE-n,n,SIZE)[0]
    with zipfile.ZipFile(io.BytesIO(z))as f:
        contents={v.filename:(v.header_offset+SIZE-n,v)for v in f.infolist()}
    assert sum(k.startswith("S32-M441_npy/ir_")for k in contents)==441
    return contents,sha(z)


def member(contents,name):
    off,v=contents["S32-M441_npy/"+name]
    assert v.compress_type==zipfile.ZIP_DEFLATED and 0<off<SIZE
    n=v.compress_size+256
    p=min(n,SIZE-off)
    parts=[]
    for a in range(0,p,4*1024**2):
        parts.append(request(ZIP,off+a,min(4*1024**2,p-a),SIZE)[0])
    b=b"".join(parts)
    assert b[:4]==b"PK\x03\x04"
    n,m=struct.unpack_from("<HH",b,26)
    assert b[30:30+n].decode()==v.filename
    start=30+n+m
    payload=b[start:start+v.compress_size]
    buf=zlib.decompress(payload,-15)
    assert len(payload)==v.compress_size and len(buf)==v.file_size
    assert zlib.crc32(buf)==v.CRC
    return buf,[off,v.compress_size,v.CRC,sha(payload),sha(buf)]


def positions(contents):
    q={}
    digests={}
    for s in ("pos_src.npy","data.json","pos_mic.npy"):
        b,h=member(contents,s)
        digests[s]=h
        q[s]=json.loads(b)if s.endswith("json")else np.load(io.BytesIO(b),allow_pickle=False)
    a=q["data.json"]
    assert [a[k]for k in ("samplerate","ir length","number of sources","number of points")]==[48000,32768,32,441]
    p=q["pos_mic.npy"]
    assert p.shape==(441,3)and np.max(abs(p[:,2]))<1.e-6
    assert q["pos_src.npy"].shape==(32,3)
    ix=np.rint(p[:,:2]*20+10).astype(int)
    assert np.allclose((ix-10)/20,p[:,:2])
    order={tuple(v):k for k,v in enumerate(ix)}
    assert len(order)==441 and ix.max()==20 and ix.min()==0
    for j,v in enumerate(p):
        assert np.allclose([a["ir_"+str(j)]["pos"][w]for w in "xyz"],v)
    return np.array([order[z] for z in CELLS]),digests


def mesh(dest,work,workers=2):
    if S.saved(dest,"Mesh"):return
    parts,h=zipped()
    ids,ref=positions(parts)
    q=np.empty((108,32,8960+20),dtype="f4")
    def one(item):
        i,j=item
        fn=f"ir_{j}.npy"
        f=work/("Mesh_"+str(j)+".json")
        m=work/("Mesh_"+str(j)+".npy")
        if f.exists():
            doc=read(f)
            assert sha(m.read_bytes())==doc["checksum"] and doc["directory"]==h
            q[i]=np.load(m,allow_pickle=False)
            return doc["source"]
        b,meta=member(parts,fn)
        a=np.load(io.BytesIO(b),allow_pickle=False)
        assert a.shape==(32,32768) and a.dtype==np.float64
        assert np.isfinite(a).all()
        q[i]=a[:,:q.shape[-1]]
        tmp=io.BytesIO()
        np.save(tmp,q[i],allow_pickle=False)
        put(m,tmp.getvalue())
        write(f,dict(checksum=sha(m.read_bytes()),directory=h,source=meta))
        print("Mesh",i,j,flush=True)
        return meta
    with ThreadPoolExecutor(workers)as pool:
        tape=list(pool.map(one,enumerate(ids)))
    time,names=table("Mesh","Mesh",np.tile(MESH,(32,1)))
    v=readout(q,"Mesh",time)
    assert len(v)==3072
    S.deposit(dest,"Mesh",v,names,time.reshape(-1,7),source=ZIP,directory=h,
              meta=ref,idsRaw=ids.tolist(),digests=tape,group="Mesh")
    print("Mesh complete",len(v),flush=True)

def header(buf,name):
    import h5py
    # Stop if a provider changes the header or spatial order.
    # Report the declared length without materializing the wavefield.
    class Prefix(io.BytesIO):
        def seek(self,k,whence=0):
            if whence==2:return super().seek(SPA+k)
            return super().seek(k,whence)
        def readinto(self,b):
            assert self.tell()+len(b)<=len(buf)
            return super().readinto(b)
    with h5py.File(Prefix(buf),"r") as f:
        v=f[name+"/room_information"]
        assert v["fs"][()]==48000
        room=int(v["room_idx"][()])
        g=f[name+"/rir_data"]
        d=g["rirs"]
        assert d.shape==(10648,5,4800) and d.dtype==np.dtype("<f4")
        assert d.chunks is None and d.id.get_offset()==H
        x=g["mic_coords"][:].reshape(22,22,22,3)
        p=g["source_coords"][:]
        assert p.shape==(5,3)and np.isfinite(p).all()
        grid=np.indices((22,22,22)).transpose(1,2,3,0)
        assert np.allclose(x-x[0,0,0],grid*.0214375,rtol=0.,atol=1.e-6)
        center=x[11,1:-1,1:-1].mean((0,1))
        a=np.rint(np.linalg.norm(p-center,axis=1)*48000./343.).astype(int)
        return room,a


def room(dest,work,idx):
    key=f"Room{idx:03}"
    if S.saved(dest,key):return
    name=f"room_{idx:03}"
    url=BASE+name+".hdf5/content"
    def fetch(start,n):
        path=work/key/str(start)
        if not path.exists():put(path,request(url,start,n,SPA)[0])
        b=path.read_bytes()
        assert len(b)==n
        return b
    buf=fetch(0,H)
    rid,a=header(buf,name)
    time,names=table(key,"Room",a[:,None]+np.arange(12,193,12))
    tape=[]
    q=np.empty((108,5,4800),dtype="f4")
    for i in np.unique(I):
        use=I==i
        z=J[use]
        lo=int(z.min())
        count=int(z.max())-lo+1
        off=H+((11*22+1+int(i))*22+1+lo)*5*4800*4
        n=count*5*4800*4
        b=fetch(off,n)
        q[use]=np.frombuffer(b,"<f4").reshape(count,5,4800)[z-lo]
        tape.append([off,n,sha(b)])
    v=readout(q,"Room",time)
    assert len(v)==160 and np.isfinite(q).all()
    S.deposit(dest,key,v,names,time.reshape(-1,7),source=url,header=sha(buf),
              center=a.tolist(),digests=tape,group=key,idx=rid)
    print("Room complete",key,rid,len(v),flush=True)
    for off,n,h in tape:
        p=work/key/str(off)
        assert p.stat().st_size==n and sha(p.read_bytes())==h
        p.unlink()


def rooms(dest,work,workers=2):
    with ThreadPoolExecutor(workers)as pool:
        list(pool.map(lambda k:room(dest,work,k),range(32)))
    print("Rooms complete",flush=True)
