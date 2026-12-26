"""Range reads on a specific real, uncompressed Arrow release. No field downloads at import."""
import concurrent.futures as cf
from hashlib import sha256
from pathlib import Path
import json,struct,re,time
import numpy as np
import requests
from . import protocol as P


SCHEDULE=Path(__file__).with_name("schedule.json")
DIGEST="cb07eb3fc40f24b0d4648c69ad878107895ed913b194a4b1f6af6b7431d507c5"


def schedule():
    assert P.blob(SCHEDULE)==DIGEST
    return json.loads(SCHEDULE.read_bytes())["tasks"]


def acquire(url,start,end):
    assert url.startswith(P.URL) and ".." not in url
    assert 0<=start<end and end-start<=4*1024*1024
    headers={"Range":f"bytes={start}-{end-1}","Accept-Encoding":"identity"}
    for i in range(6):
        try:
            with requests.get(url,headers=headers,stream=True,timeout=(10,40))as r:
                actual=r.headers.get("Content-Range","")
                assert r.status_code==206 and actual.startswith(f"bytes {start}-{end-1}/"),r.status_code
                body=r.raw.read(end-start+1)
                assert len(body)==end-start
                return body,int(actual.split("/")[-1])
        except (requests.exceptions.RequestException,AssertionError,ValueError,OSError)as e:
            if i==5:raise RuntimeError((url[len(P.URL):],start,end,type(e).__name__))from None
            time.sleep(2**i)


def record(b,first=True):
    # Decode one uncompressed IPC record batch, optionally after its schema.
    def u(o,t="<I"):return struct.unpack_from(t,b,o)[0]
    def offsets(ref,k):
        vtable=ref-u(ref,"<i")
        if 4+2*k>=u(vtable,"<H"):return None
        off=u(vtable+4+2*k,"<H")
        return (ref+off)if off else None
    def link(start):return start+u(start)
    def message(start):
        assert u(start)==4294967295
        top=link(start+8)
        kind=u(offsets(top,1),"<B")
        body=link(offsets(top,2))
        return start+8+u(start+4),kind,body,top
    i=0
    if first:
        i,kind,_,_=message(0)
        assert kind==1
    i,kind,body,top=message(i)
    assert kind==3 and not offsets(body,3)
    a=link(offsets(body,2))
    assert 11<u(a)<100
    pairs=[struct.unpack_from("<qq",b,a+4+j*16)for j in range(u(a))]
    n=u(offsets(body,0),"<q")
    raw=u(offsets(top,3),"<q")
    assert 0<n<=4 and 0<i<len(b)
    assert all(0<=start<=start+length<=raw for start,length in pairs)
    off=list(struct.unpack_from("<"+"i"*(n+1),b,i+pairs[1][0]))
    assert off[0]==0 and np.all(np.diff(off)>0) and off[-1]<=pairs[2][1]
    names=[b[i+pairs[2][0]+s:i+pairs[2][0]+t].decode("ascii")for s,t in zip(off,off[1:])]
    return n,i,raw,pairs,names


def locations(meta,t):
    assert meta["sha"]==P.REVISION and meta["id"]==P.PROJECT
    files=[v["rfilename"]for v in meta["siblings"]if
           v["rfilename"].startswith(t+"/hf_dataset/real/data-") and
           v["rfilename"].endswith(".arrow")]
    assert files==[f"{t}/hf_dataset/real/data-{j:05}-of-{len(files):05}.arrow"for j in range(len(files))]
    return files


def entry(f):
    t=f.split("/")[0]
    data,size=acquire(P.URL+f,0,4096)
    start=0
    rows={}
    while start<size-8:
        if start:
            data,sz=acquire(P.URL+f,start,start+4096)
            assert sz==size
        item,start=chunk(f,t,start,data,size)
        assert start<=size-8 and not set(item)&set(rows)
        rows.update(item)
    assert start==size-8 and len(rows)<=4
    return rows


def chunk(f,t,start,data,size):
    n,here,r,pairs,names=record(data,first=start==0)
    q=start+here
    assert r>0 and q+r+8<=size
    tag=6 if t=="combustion"else 9
    field=tag-1
    g=q+pairs[tag+1][0]
    h=q+sum(pairs[tag+5])
    shape,sz=acquire(P.URL+f,g,h)
    assert sz==size
    dims=np.stack([np.frombuffer(shape,"<i4",n,q+pairs[k][0]-g) for k in (tag+1,tag+3,tag+5)],1)
    size_t=np.prod(dims.astype(np.int64),1)*4
    assert (dims>0).all() and size_t.sum()==pairs[field][1]
    # Validate the data-column offsets independently of the decoded shape.
    a=q+pairs[field-1][0]
    w=4*(n+1)
    if a+w<=start+len(data):offset=data[a-start:a-start+w]
    else:offset,sz=acquire(P.URL+f,a,a+w)
    assert sz==size and pairs[field-1][1]>=w
    assert np.array_equal(np.frombuffer(offset,"<i4"),np.r_[0,size_t.cumsum()])
    meta=dict(shard=f,length=size,prefix=sha256(data).hexdigest(),
              shapes=sha256(shape).hexdigest(),offsets=sha256(offset).hexdigest())
    return {key:dict(meta,shape=dims[j].tolist(),byte=int(q+pairs[field][0]+size_t[:j].sum()))
            for j,key in enumerate(names)},q+r


def gather(meta,dest,t,workers=3):
    need={z["id"]for z in schedule()[t]}
    files=locations(meta,t)
    dest.mkdir(exist_ok=True,parents=True)
    def one(f):
        p=dest/(t+"_"+f.split("/")[-1]+".json")
        if p.is_file():return json.loads(p.read_bytes())
        item=entry(f)
        tmp=p.with_suffix(".part")
        tmp.write_text(json.dumps(item,sort_keys=True),encoding="utf8")
        tmp.replace(p)
        return item
    rows={}
    with cf.ThreadPoolExecutor(workers)as pool:
        for j,item in enumerate(pool.map(one,files)):
            assert not set(item)&set(rows)
            rows.update(item)
            if j%12==11:print("header",t,j+1,len(files),flush=True)
    assert need.issubset(rows)
    return {k:rows[k]for k in sorted(need)}


def scan(meta,dest,workers=3):
    for t in P.TASKS:
        found=gather(meta,dest,t,workers)
        p=dest/(t+".json")
        raw=(json.dumps(found,sort_keys=True,indent=1)+"\n").encode()
        if p.is_file():assert p.read_bytes()==raw
        else:p.write_bytes(raw)
        print("mapped",t,len(found),sorted(set(tuple(i["shape"])for i in found.values())),flush=True)
