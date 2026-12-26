"""Acquire published measurement files without labels, scores or model fitting.

The room source is Zenodo 19656813, the guided-wave source is 5105861.
Refer to FIELD.md for citations, sample units and the analysis contract.
Reads only regular published HDF5 arrays, never extracts ZIP paths.
"""
import hashlib,io,json,os,re,struct,time,zlib
from pathlib import Path
import requests

ROOM=("4a8c756cadac33326b5bcae02135df95","4389f43bc7b06b9d01c11a8d97c72316",
      "7cec9ca609e48645f0190016a124f22d","a548631f867e2711dd4776a0824f615e")
PLATE={
 "Intact":((3733776,21411,156,2533460995),(1911104640,1014529498,21672,567894095),(9336,4824,1014551270,3263200600)),
 "FirstImpact":((3733776,21411,166,4074987688),(1911104640,1014578713,21687,2604182846),(9336,4823,1014600505,1128901241)),
 "SecondImpact":((3733776,21409,168,2321203340),(1911104640,1016907372,21688,1333592734),(9336,4823,1016929166,1103359694))}
KEYS=("coordinates","data_z","time")
TONE="BURST_100kHz_5HC_9Vpp_x10"
BASE="https://zenodo.org/api/records/"


def checksum(path):
    h=hashlib.sha256()
    with path.open("rb")as f:
        for b in iter(lambda:f.read(2**20),b""):h.update(b)
    return h.hexdigest()


def request(session,url,start,end):
    for j in range(9):
        try:
            with session.get(url,stream=True,timeout=(18,95),headers={
                    "Range":f"bytes={start}-{end-1}","Accept-Encoding":"identity"})as r:
                if r.status_code==429:
                    time.sleep(min(180,max(4,int(r.headers.get("Retry-After","45")))))
                    continue
                r.raise_for_status()
                cr=r.headers.get("Content-Range","")
                assert r.status_code==206 and re.fullmatch(f"bytes {start}-{end-1}/[0-9]+",cr)
                a=r.content
                if len(a)!=end-start:raise IOError("truncated range")
                return a,int(cr.split("/")[-1])
        except (OSError,ValueError,AssertionError)as e:
            if j==8:raise
            print("retry",j,start,type(e).__name__,flush=True)
            time.sleep(min(50,3*2**j))
    raise TimeoutError("server is still rate limiting")


def get(session,url,a,b,p,total):
    if p.exists():assert p.stat().st_size==b-a;return
    f=p.with_suffix(p.suffix+".part")
    cur=f.stat().st_size if f.is_file()else 0
    assert 0<=cur<=b-a
    with f.open("ab")as dest:
        while a+cur<b:
            end=min(b,a+cur+32*1024**2)
            data,n=request(session,url,a+cur,end)
            assert n==total
            dest.write(data)
            cur+=len(data)
            if cur%(128*1024**2)==0 or end==b:
                print("bytes",p.stem,cur,b-a,flush=True)
                dest.flush()
    assert f.stat().st_size==b-a
    os.replace(f,p)


def room(root,i,session):
    dst=root/("room"+str(i))
    dst.mkdir(exist_ok=True)
    p=dst/"rir.h5"
    url=BASE+"19656813/files/Raw_A_ir_48k_sp"+str(i)+".h5/content"
    _,n=request(session,url,0,32)
    assert 1223424000-2000000<n<1223424000+2000000
    get(session,url,0,n,p,n)
    # The published checksum checks transfer against the record.
    h=hashlib.md5()
    with p.open("rb")as f:
        for b in iter(lambda:f.read(2**20),b""):h.update(b)
    assert h.hexdigest()==ROOM[i-1]
    return dst,dict(url=url,md5=h.hexdigest(),files={p.name:checksum(p)})


def plate(root,state,session):
    dst=root/state
    dst.mkdir(exist_ok=True)
    stem="OGW_CFRP_Stringer_Wavefield_"+state
    url=BASE+"5105861/files/"+stem+".zip/content"
    files={}
    for k,(n,z,off,crc)in zip(KEYS,PLATE[state]):
        name=f"{stem}/{TONE}/{k}.h5".encode()
        head,total=request(session,url,off,off+30+len(name)+12)
        q=struct.unpack("<4s5H3I2H",head[:30])
        assert q[0]==b"PK\x03\x04" and q[2]==0 and q[3]==8
        assert q[6:9]==(crc,z,n) and q[-2]==len(name)and head[30:30+len(name)]==name
        start=off+30+q[-2]+q[-1]
        p=dst/(k+".h5")
        packed=dst/(k+".compressed")
        if not p.exists():
            get(session,url,start,start+z,packed,total)
            tmp=dst/(k+".expanded")
            decoder=zlib.decompressobj(-15)
            count=0
            check=0
            with packed.open("rb")as r,tmp.open("wb")as w:
                for block in iter(lambda:r.read(1024*1024),b""):
                    u=decoder.decompress(block,min(64*1024**2,n-count+1))
                    assert not decoder.unconsumed_tail and not decoder.unused_data
                    count+=len(u)
                    assert count<=n
                    check=zlib.crc32(u,check)
                    w.write(u)
            assert decoder.eof and count==n and check==crc
            os.replace(tmp,p)
        assert p.stat().st_size==n
        check=0
        with p.open("rb")as r:
            for block in iter(lambda:r.read(2**20),b""):check=zlib.crc32(block,check)
        assert check==crc
        files[p.name]=checksum(p)
    return dst,dict(url=url,tone=TONE,files=files)


def job(root,label):
    root.mkdir(parents=True,exist_ok=True)
    t=time.monotonic()
    with requests.Session()as s:
        if label in PLATE:d,r=plate(root,label,s)
        else:
            assert re.fullmatch("room[1-4]",label)
            d,r=room(root,int(label[-1]),s)
    p=d/"checks.json"
    data=json.dumps(r,sort_keys=True,separators=(",",":")).encode()
    if p.exists():assert p.read_bytes()==data
    else:
        with p.open("xb")as f:f.write(data)
    print("verified",label,checksum(p),round(time.monotonic()-t,2),flush=True)


if __name__=="__main__":
    import sys
    for key in sys.argv[2:]:job(Path(sys.argv[1]),key)
