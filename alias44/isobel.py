"""Select only reserved positions from the ISOBEL ZIP64 file.

Curator only. No user data, executable members, raw sound, interpolation
or alignment. All packet values use the native grid and clock.
"""
from concurrent.futures import ThreadPoolExecutor,as_completed
import io,re,zipfile
import numpy as np
from scipy.io import loadmat
from scipy.signal import firwin,lfilter
from design43 import archive as B,records as R,isolate as I

ID="4501339"
N=39177489615
START=39170072232
KEY="ISOBEL_SF_Dataset.zip"
PIN="215baf929ca740e463795ca5783b603a564fca6361840897af6ae965c3544fce"
ROOMS=("Room B","VR Lab","Listening Room","Product Room")
TAPS=((320,(16,32,48)),(860,(8,12,16)))
FREQ=48000
CUT=np.arange(128)*48+512
CAP=int(CUT[-1]+96+1)
B.ITEMS[ID]=KEY,N,PIN


def inventory(root):
    path=root/"directory.bin"
    if not path.is_file():
        f=io.BytesIO()
        B.download(ID,START,N,f)
        R.put(path,f.getvalue())
    chunk=path.read_bytes()
    assert len(chunk)==N-START

    class Directory(io.RawIOBase):
        pos=0
        def read(self,size=-1):
            assert self.pos>=START
            if size<0:size=N-self.pos
            data=chunk[self.pos-START:self.pos-START+size]
            self.pos+=len(data)
            return data
        def seek(self,at,whence=0):
            self.pos=at+(0,self.pos,N)[whence]
            return self.pos
        def tell(self):return self.pos
    with zipfile.ZipFile(Directory())as z:
        members=z.filelist
    rows=[[r.filename,r.file_size,r.compress_size,r.header_offset,r.CRC,r.compress_type] for r in members]
    assert len(rows)==47010 and R.pin(rows)==PIN
    keep={}
    for member in members:
        match=re.fullmatch(r"([^/]+)/[^/]+_SoundField_IRs/source_([12])/h_(\d+)/idxX_(\d+)_idxY_(\d+)\.mat",
                           member.filename)
        if not match:continue
        room=ROOMS.index(match[1])
        source,h,x,y=map(int,match.groups()[1:])
        if h!=(100 if room==0 else 130):continue
        code=(room,source,x-7,y-7)
        assert code not in keep
        keep[code]=member
    return keep


def geometry():
    from design43 import aperture,forward
    _,p,c,_=aperture.layout()
    q=np.r_[p,c][forward.columns()]
    coords=sorted(set(map(tuple,q[:,:2].tolist())))
    core=[(x,y) for x in range(8,12) for y in range(8,12)]
    assert len(coords)==28 and q.shape==(83,3)
    assert all(min(x,y)<5 or max(x,y)>=15 for x,y in coords)
    assert q[:,2].max()==0 and q[:,2].min()==-4
    return q,coords,core


def specs(f):
    return firwin(257,f,window="hann",fs=FREQ,scale=True)


def signal(f):
    s=loadmat(io.BytesIO(f.read()),variable_names=["ImpulseResponse"])["ImpulseResponse"]
    assert s.dtype==np.float64 and s.shape==(65536,1) and np.isfinite(s).all()
    w=np.stack([lfilter(specs(f),[1.],s[:CAP,0]) for f,_ in TAPS])
    assert np.isfinite(w).all()
    return w


def key(pos):
    i,s,x,y=pos
    return f"r{i}s{s}x{x:02d}y{y:02d}"


def acquire(root,member,pos):
    code=key(pos)
    values=root/(code+".npy")
    mark=root/(code+".json")
    if not mark.is_file():
        w,metadata=B.unpack(root,ID,member,signal)
        raw=I.array(w)
        R.put(values,raw)
        R.put(mark,R.encode(dict(pos=list(pos),file=R.sha(raw),**metadata)))
    a=R.read(mark)
    assert a["name"]==member.filename and a["file"]==R.checksum(values)
    assert a["crc"]==member.CRC and a["pos"]==list(pos)
    return a


def snapshots(root,room,source,q,coords,core):
    def stack(coords):
        return np.stack([np.load(root/(key((room,source,x,y))+".npy"),allow_pickle=False)
                         for x,y in coords])
    v=stack(coords)
    t=stack(core)
    ids=np.array([coords.index((x,y))for x,y,_ in q])
    ix=q[:,2]
    out=[]
    ans=[]
    labels=[]
    for b,(fc,gaps)in enumerate(TAPS):
        for gap in gaps:
            obs=CUT[:,None]+gap*ix[None]
            assert obs.min()>=256 and obs.max()==CUT[-1]
            out.append(v[ids,b,obs])
            ans.append((t[:,b,CUT+2*gap]-t[:,b,CUT+gap]).T)
            labels.extend([(room,source,fc,gap,j)for j in range(128)])
    assert len(labels)==768
    return np.concatenate(out),np.concatenate(ans),labels


def prepare(root,workers=2):
    folder=root/"isobel"
    folder.mkdir(exist_ok=True,parents=True)
    files=inventory(folder)
    q,coords,core=geometry()
    groups=[(i,s) for i in range(4) for s in (1,2)]
    plan=[(i,s,x,y)for i,s in groups for x,y in coords+core]
    assert len(set(plan))==352 and all(t in files for t in plan)
    order=sorted(plan,key=lambda p:files[p].header_offset)
    tags={}
    with ThreadPoolExecutor(workers)as pool:
        pending={pool.submit(acquire,folder,files[p],p):p for p in order}
        for j,p in enumerate(as_completed(pending),1):
            tags[key(pending[p])]=p.result()
            if j%16==0:print("MAT members",j,flush=True)
    a,y,labels=zip(*(snapshots(folder,i,s,q,coords,core)for i,s in groups))
    a=np.concatenate(a).astype("<f4")
    y=np.concatenate(y).astype("<f4")
    meta=np.concatenate(labels).astype("<i4")
    assert a.shape==(6144,83)and y.shape==(6144,16)and meta.shape==(6144,5)
    info=dict(directory=PIN,pieces=tags)
    for k,arr in [("report",a),("sealed",y),("groups",meta)]:
        assert np.isfinite(arr).all()
        path=folder/(k+".npy")
        R.put(path,I.array(arr))
        info[k]=R.checksum(path)
    R.put(folder/"manifest.json",R.encode(info))
    print("ISOBEL complete",len(tags),R.pin(info),flush=True)
    return info
