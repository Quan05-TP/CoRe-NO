"""Streaming reader for Cheng et al. 2026 (Zenodo v1, CC BY 4.0).

Read only scheduled snapshots. Verify ZIP member CRC, VTK topology,
scalar channel, timestamp, and coverage before averaging any fields.
Do not extract or execute any files from the public archives.
"""
from pathlib import Path
from urllib.parse import quote
import io,sys,time,struct,zlib,re,json,zipfile
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor,as_completed
import numpy as np
from observatory.h15.ranges import request,write,read,sha,npfile
from transfer24 import archive as C

FILES=(("perm=[0.9 1.1].zip",490640929,1),("perm=[0.5 2].zip",491040901,1),
       ("Uniform.zip",1288284104,11),("perm=[0.1, 10].zip",16493980093,79))
TIMES=tuple(range(106,121))
BASE="https://zenodo.org/records/18449273/files/"
FOLDER="Porous"
PATTERN=re.compile(r"^(?P<part>[^/]+)/(?P<L>[^/]+)/(?P<N>[^/]+)/Ra=(?P<ra>[0-9]+)yes-pertuba-ypl2-CF_init--RB1-AFiD--time=(?P<time>[0-9]+)_step=(?P<step>[0-9]+)_tsize=0.1_mesh=(?P<n>[0-9]+)x(?P<m>[0-9]+)_exam=2_sol(?:_relative=[24])?\.vts$")


def url(k):
    return BASE+quote(FILES[k][0])+"?download=1"


class Tail(io.RawIOBase):
    def __init__(self,k):
        self.k=k
        self.size=FILES[k][1]
        self.pos=0
        self.at=self.size
        self.last=b""

    def seek(self,off,whence=0):
        self.pos=off+(0,self.pos,self.size)[whence]
        if self.pos<0:
            raise ValueError("before start")
        return self.pos

    def tell(self):
        return self.pos

    def read(self,k=-1):
        if self.pos>=self.size:
            return b""
        n=min(self.size-self.pos,k) if k>=0 else self.size-self.pos
        if self.pos<self.at:
            size=max(65536,self.size-self.pos)
            if size>12*2**20:
                raise ValueError("huge manifest")
            self.at=self.size-size
            self.last=request(url(self.k),self.at,size,self.size)[0]
        a=self.pos-self.at
        self.pos+=n
        return self.last[a:a+n]


def plan(k,table):
    records={}
    for row in table:
        name,off,size,n,alg,crc=row
        m=PATTERN.fullmatch(name)
        if not m:
            continue
        key=name.split("--time")[0]
        t=int(m["time"])
        if t not in TIMES:
            continue
        nx,nz=int(m["n"]),int(m["m"])
        if (alg!=8 or off+n>FILES[k][1] or int(m["step"])!=t*100
             or (nx,nz)not in ((1000,200),(2000,400))or not 40*nx*nz<=size<=40*nx*nz+120000
             or not 0<n<24000000):
            raise ValueError("schedule")
        case=records.setdefault(key,dict(archive=k,condition=key,ra=int(m["ra"]),
                  length=float(m["L"].split("=")[-1]),shape=[nx,nz],frames={}))
        if case["shape"]!=[nx,nz] or t in case["frames"]:
            raise ValueError("mesh changed or repeat")
        case["frames"][t]=row
    if len(records)!=FILES[k][-1]:
        raise ValueError(("run count",k,len(records)))
    for case in records.values():
        if sorted(case["frames"])!=list(TIMES):
            raise ValueError("incomplete times")
    return [records[v]for v in sorted(records)]


def manifest(root):
    out=[]
    for k in range(4):
        f=root/"indexes"/f"porous{k}.json"
        if not f.exists():
            with zipfile.ZipFile(Tail(k))as z:
                rows=[[v.filename,v.header_offset,v.file_size,v.compress_size,
                   v.compress_type,v.CRC]for v in z.infolist()]
            write(f,rows)
        out.extend(plan(k,C.doc(f)))
    if sum(FILES[k][-1]for k in range(4))!=len(out):
        raise ValueError("catalogue")
    return out


def fetch(k,row,chunk=2**20):
    name,offset,m,n,alg,crc=row
    size=min(n+1024,FILES[k][1]-offset)
    d=zlib.decompressobj(-15)
    pieces=[]
    left=n
    remain=m
    for at in range(0,size,chunk):
        v=request(url(k),offset+at,min(size-at,chunk),FILES[k][1])[0]
        if not at:
            u=struct.unpack_from("<4s5H3I2H",v)
            start=30+u[-2]+u[-1]
            if (u[0]!=b"PK\x03\x04"or u[3]!=8 or start>1024 or
                     v[30:30+u[-2]].decode()!=name):
                raise ValueError("member header")
            v=v[start:]
        s=v[:left]
        left-=len(s)
        raw=d.decompress(s,remain+1)
        remain-=len(raw)
        if remain<0 or d.unused_data or d.unconsumed_tail:
            raise ValueError("member size")
        pieces.append(raw)
        if not left:
            break
    if left or remain or not d.eof:
        raise ValueError("member truncated")
    raw=b"".join(pieces)
    if len(raw)!=m or zlib.crc32(raw)!=crc:
        raise ValueError("member checksum")
    return raw


def scalar(raw,shape):
    end=raw.index(b'<AppendedData')
    head=raw[:end]
    if not head.startswith(b'<?xml version="1.0"?>') or b'<!' in head or end>120000:
        raise ValueError("XML header")
    node=ET.fromstring(head+b'</VTKFile>')
    if (node.tag!="VTKFile"or node.attrib["byte_order"]!="LittleEndian"
            or node.attrib["type"]!="StructuredGrid"):
        raise ValueError("VTK")
    start=raw.index(b'_',end)+1
    if b'encoding="raw"'not in raw[end:start]:
        raise ValueError("binary")
    point=node[0]
    nx,nz=shape
    if list(map(int,point.attrib["WholeExtent"].split()))!=[0,nx-1,0,nz-1,0,0]:
        raise ValueError("extent")
    prefix={"UInt32":"<I","UInt64":"<Q"}[node.attrib.get("header_type","UInt32")]
    width=struct.calcsize(prefix)
    out=np.empty((nx,nz))
    cover=np.zeros_like(out,dtype="i2")
    at=start
    for piece in point:
        i,I,j,J,k,K=map(int,piece.attrib["Extent"].split())
        w=I-i+1
        h=J-j+1
        if k or K or not (0<=i<=I<nx and 0<=j<=J<nz):
            raise ValueError("piece")
        def load(item,d):
            nonlocal at
            t=start+int(item.attrib["offset"])
            if (item.attrib["type"]!="Float64"or item.attrib["format"]!="appended"
                    or int(item.attrib.get("NumberOfComponents","1"))!=d or t!=at):
                raise ValueError("layout")
            n=struct.unpack_from(prefix,raw,t)[0]
            if n!=8*w*h*d:
                raise ValueError("block")
            at=t+width+n
            return np.frombuffer(raw,dtype="<f8",count=n//8,offset=t+width).reshape(
                        h,w,d).transpose(1,0,2)
        u=load(piece.find("Points")[0],3)
        if (np.any(u[:,:,0]!=np.arange(i,I+1)[:,None])or
               np.any(u[:,:,1]!=np.arange(j,J+1)) or np.any(u[:,:,2])):
            raise ValueError("native coordinates")
        items=piece.find("PointData")
        # Older binary files store components side by side, with the
        # concentration channel last. Later files name them individually.
        if len(items)==1:
            v=load(items[0],2)[:,:,1]
        elif (len(items)==2 and items[0].attrib["Name"].endswith(".pressure")
                and items[1].attrib["Name"].endswith((".concetration",".concentration"))):
            load(items[0],1)
            v=load(items[1],1)[:,:,0]
        else:
            raise ValueError("channel labels")
        out[i:I+1,j:J+1]=v
        cover[i:I+1,j:J+1]+=1
    if (np.any(cover!=1) or not np.isfinite(out).all()
           or out[:,0].mean()>=.33 or out[:,-1].mean()<=.67 or np.abs(out).max()>3.):
        raise ValueError("physical identity")
    return out


def pixel(root,run,t,case):
    path=root/"staging"/FOLDER/str(run)/f"{t}.npz"
    row=case["frames"][t]
    if not path.exists():
        raw=fetch(case["archive"],row,chunk=3<<20)
        field=scalar(raw,case["shape"])
        nx,nz=field.shape
        v=field.reshape(20,nx//20,20,nz//20).mean((1,3)).astype("<f4")
        npfile(path,frame=v,digest=sha(raw),channel=sha(field.tobytes()),crc=row[-1],
              name=row[0],stats=[field[:,0].mean(),field[:,-1].mean()])
    p=read(path)
    if (int(p["crc"])!=row[-1] or str(p["name"])!=row[0] or p["frame"].shape!=(20,20)
             or not np.isfinite(p["frame"]).all()):
        raise ValueError("staging")
    return p


def confirm(root,cases):
    ids=set()
    rows=[]
    for i,c in enumerate(cases):
        seq=[pixel(root,i,t,c)for t in TIMES]
        hashes=[str(p["channel"])for p in seq]
        v=np.stack([p["frame"]for p in seq])
        key=sha(v.tobytes())
        if key in ids:
            raise ValueError("duplicate trajectory")
        ids.add(key)
        x,y=C.masked(v[None])
        C.save(root/"sealed",FOLDER,i,x,y,archive=c["archive"],ra=c["ra"],length=c["length"],
            shape=c["shape"],condition=c["condition"],trace=key,channels=hashes,
            members=[str(p["digest"])for p in seq],plates=[p["stats"].tolist()for p in seq])
        rows.append(C.doc(root/"sealed"/FOLDER/"proof"/f"{i}.json"))
    f=root/"sealed"/FOLDER/"catalogue.json"
    write(f,rows)
    print("verified",len(ids),sha(f.read_bytes()),flush=True)


def collect(root,n):
    cases=manifest(root)
    work=[(i,t)for i in range(len(cases))for t in TIMES]
    # Shuffle on whole archive, so the transfer estimate includes both
    # native resolutions. Place both encodings near the start.
    np.random.default_rng(202625581).shuffle(work)
    t0=time.perf_counter()
    fail=[]
    with ThreadPoolExecutor(max_workers=n) as pool:
        def run(u):
            i,t=u
            pixel(root,i,t,cases[i])
        jobs={pool.submit(run,u):u for u in work}
        for j,f in enumerate(as_completed(jobs),1):
            try:
                f.result()
            except OSError as e:
                fail.append(jobs[f])
                print("failed",jobs[f],str(e)[:86],flush=True)
            except Exception:
                for pending in jobs:
                    pending.cancel()
                print("check",jobs[f],flush=True)
                raise
            if j<=3 or not j%8:
                print("validated",j,len(fail),round(time.perf_counter()-t0,2),flush=True)
    if fail:
        raise OSError(len(fail))
    confirm(root,cases)


if __name__=="__main__":
    collect(Path(sys.argv[1]),int(sys.argv[2]))
