"""Stream the selected ZIP members into a bounded local scratch directory.

No extraction of paths, code execution, archive-wide response cache or
application cookies. Only preselected data and metadata members are read.
"""
import zipfile,io,time,tempfile,json,struct,zlib,os
from hashlib import sha256
import requests
import numpy as np
import h5py


ROOT="https://zenodo.org/api/records/"
HEAT="15837413"
SPEED="16841901"
ITEMS={
    HEAT:("RIHAC_dataset.zip",5745705783,
        "c19dbf7fbe4eb97da49973c74d9410b2da97b488c29bd51df1de808b194d263e"),
    SPEED:("heatedCylinder2d.cdb.zip",249328884,
        "d31191890a6c409ebe51c68a4365ecd7f97387b2934e6cb9de6b768f412468c4")}


def freeze(x):
    return json.dumps(x,sort_keys=True,allow_nan=False,separators=(",",":")).encode()


def record(path,x):
    b=freeze(x)
    if path.is_file():
        assert path.read_bytes()==b
        return
    tmp=path.with_suffix(".part")
    tmp.write_bytes(b)
    os.replace(tmp,path)


def domain(key):
    name,n,_=ITEMS[key]
    return ROOT+key+"/files/"+name+"/content",n


def download(key,start,stop,fp):
    url,n=domain(key)
    assert 0<=start<stop<=n
    for attempt in range(7):
        try:
            fp.seek(0)
            fp.truncate(0)
            with requests.get(url,stream=True,headers={"Range":f"bytes={start}-{stop-1}",
                              "Accept-Encoding":"identity"},timeout=(14,70))as reply:
                reply.raise_for_status()
                assert reply.status_code==206 and reply.headers.get("Content-Range")==f"bytes {start}-{stop-1}/{n}"
                for chunk in reply.iter_content(2**19):fp.write(chunk)
            if fp.tell()!=stop-start:raise IOError("truncated")
            fp.seek(0)
            return
        except (OSError,requests.RequestException,AssertionError)as e:
            if attempt==6:raise
            print("retry",key,start,stop,type(e).__name__,attempt,flush=True)
            time.sleep(2**attempt+1)


def members(key):
    _,n=domain(key)
    start=n-400000
    streamer=io.BytesIO()
    download(key,start,n,streamer)
    buf=streamer.getvalue()

    class Tail(io.RawIOBase):
        pos=0
        def read(self,size=-1):
            assert self.pos>=start
            if size<0:size=n-self.pos
            data=buf[self.pos-start:self.pos-start+size]
            self.pos+=len(data)
            return data
        def seek(self,at,whence=0):
            self.pos=at+(0,self.pos,n)[whence]
            return self.pos
        def tell(self):return self.pos
    with zipfile.ZipFile(Tail())as z:
        rows=z.filelist
        x=[[r.filename,r.file_size,r.compress_size,r.header_offset]for r in rows]
        assert sha256(freeze(x)).hexdigest()==ITEMS[key][2]
        assert len(set(t.filename for t in rows))==len(rows)
        return {r.filename:r for r in rows}


def unpack(folder,key,r,read):
    begin=r.header_offset
    finish=begin+320+r.compress_size
    assert r.file_size<400000000 and r.compress_type in (0,8)
    with tempfile.TemporaryFile(dir=folder)as body,tempfile.TemporaryFile(dir=folder)as f:
        download(key,begin,finish,body)
        hdr=body.read(30)
        assert hdr[:4]==b"PK\x03\x04"
        a,b=struct.unpack_from("<HH",hdr,26)
        assert body.read(a)==r.filename.encode() and 30+a+b<=320
        assert r.compress_type==struct.unpack_from("<H",hdr,8)[0]
        body.seek(b,1)
        h=sha256()
        crc=0
        dec=zlib.decompressobj(-15)if r.compress_type else None
        left=r.compress_size
        while left:
            raw=body.read(min(2**18,left))
            assert raw
            left-=len(raw)
            data=dec.decompress(raw)if dec else raw
            h.update(data)
            crc=zlib.crc32(data,crc)
            f.write(data)
            assert f.tell()<=r.file_size
        assert f.tell()==r.file_size and crc==r.CRC
        if dec:assert dec.eof and not dec.unused_data
        f.seek(0)
        return read(f),dict(name=r.filename,crc=r.CRC,bytes=r.file_size,sha=h.hexdigest(),
                            offset=begin,compressed=r.compress_size)


def virtual(f):
    with h5py.File(f,"r")as h:
        v=h["tasks"]["Temp"]
        t=h["scales/sim_time"][:]
        assert v.is_virtual and np.all(v.attrs["grid_space"]) and v.ndim==4
        assert len(t)>=256 and np.isfinite(t).all()and np.diff(t).min()>0
        return dict(shape=list(v.shape[1:]),time=t.tolist(),
                    pieces=sorted(s.file_name.split("/")[-1]for s in v.virtual_sources()))


def part(f):
    with h5py.File(f,"r")as h:
        v=h["tasks"]["Temp"]
        assert v.ndim==4 and len(v)>=256 and v.shape[1]==2
        offset=v.attrs["local_start"].tolist()
        assert offset[:2]==[0,0]
        x=v[-256:,0,:,:].transpose(0,2,1).copy()
        assert np.isfinite(x).all()
        return dict(start=offset,shape=v.attrs["global_shape"].tolist(),frames=len(v)),x


def collect(folder,workers=3):
    from concurrent.futures import ThreadPoolExecutor,as_completed
    folder.mkdir(parents=True,exist_ok=True)
    src=members(HEAT)
    root="RIHAC_dataset/selected_data/"
    refs=sorted(t for t in src if t.startswith(root)and "/snapshots_s"in t
                and t.count("/")==3 and t.endswith(".h5"))
    assert len(refs)==9
    def save(loc,out,meta):
        tmp=loc.with_suffix(".part")
        with tmp.open("wb")as f:np.save(f,out,allow_pickle=False)
        meta=dict(meta,digest=sha256(tmp.read_bytes()).hexdigest())
        os.replace(tmp,loc)
        record(loc.with_suffix(".json"),meta)
    def work(pair):
        r,loc=pair
        if loc.is_file() and loc.with_suffix(".json").is_file():
            m=json.loads(loc.with_suffix(".json").read_bytes())
            assert m["name"]==r.filename and m["digest"]==sha256(loc.read_bytes()).hexdigest()
            return
        for trial in range(3):
            try:
                (info,x),proof=unpack(folder,HEAT,r,part)
                save(loc,x,dict(proof,**info))
                return
            except Exception as e:
                if trial==2:raise
                print("member",r.filename,type(e).__name__,str(e)[:130],flush=True)
                time.sleep((trial+1)*7.)
    start=time.time()
    order=sorted(range(9),key=lambda j:sum(r.compress_size for t,r in src.items()
                                              if t.startswith(refs[j][:-3]+"/")))
    bad=[]
    total=0
    for j in order:
        d=folder/f"run{j}"
        d.mkdir(exist_ok=True)
        p=d/"virtual.json"
        if p.is_file():header=json.loads(p.read_bytes())
        else:
            meta,proof=unpack(folder,HEAT,src[refs[j]],virtual)
            header=dict(proof,**meta)
            record(p,header)
        assert header["name"]==refs[j]
        jobs=[(src[refs[j][:-3]+"/"+name],d/f"part{i}.npy")for i,name in enumerate(header["pieces"])]
        print("begin",j,len(jobs),len(header["time"]),header["shape"],flush=True)
        with ThreadPoolExecutor(workers)as pool:
            todo={pool.submit(work,pair):pair for pair in jobs}
            for num,f in enumerate(as_completed(todo),1):
                try:
                    f.result()
                    total+=1
                except Exception as e:
                    bad.append(todo[f][0].filename)
                    print("failed",bad[-1],type(e).__name__,str(e)[:188],flush=True)
                if num%5==0 or num==len(todo):print("parts",j,num,total,round(time.time()-start,2),flush=True)
        if not bad:load(d)
    print("assemble",total,len(bad),flush=True)
    if bad:raise IOError(bad)
    assert total==233


def load(folder):
    hdr=json.loads((folder/"virtual.json").read_bytes())
    _,nx,nz=hdr["shape"]
    out=np.empty((256,nz,nx),dtype=np.float64)
    mark=np.zeros(nz,dtype=int)
    result=[]
    for i,name in enumerate(hdr["pieces"]):
        loc=folder/f"part{i}.npy"
        rec=json.loads(loc.with_suffix(".json").read_bytes())
        assert rec["name"].split("/")[-1]==name
        assert rec["shape"]==hdr["shape"] and rec["frames"]==len(hdr["time"])
        assert rec["digest"]==sha256(loc.read_bytes()).hexdigest()
        piece=np.load(loc,allow_pickle=False)
        h=rec["start"][2]
        assert piece.shape[0]==256 and piece.shape[-1]==nx
        mark[h:h+piece.shape[1]]+=1
        out[:,h:h+piece.shape[1]]=piece
        result.append(rec)
    assert (mark==1).all()and np.isfinite(out).all()
    return out,hdr,result
