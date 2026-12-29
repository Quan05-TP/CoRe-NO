"""Public PDEGym chunks. Use only on the shared Linux volume. No reader or answer selection."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from collections import Counter
from pathlib import Path
import itertools
import io
import sys
import time

import h5py
import numpy as np
from . import archive as ar, horizon_data as hd, horizon_split as hs

@dataclass(frozen=True)
class Task:
    panel: str
    dataset: str
    revision: str
    rows: int
    steps: int
    channels: int
    first: int
    size: int
    offset: int = 0

    @property
    def url(self):
        return hd.BASE + "camlab-ethz/" + self.dataset + "/resolve/" + self.revision + "/solution_1.nc"

    @property
    def tag(self):
        return self.panel

    @property
    def shape(self):
        tail = (self.channels,) if self.channels > 1 else ()
        return (self.rows, self.steps) + tail + (128, 128)

    @property
    def times(self):
        return (0,) + tuple(range(self.first, self.first + 7))

TASKS = (
    Task("Phase", "ACE", "15b60d539fa0723ece1389c817f7090fa708643e", 3750, 20, 1, 7, 4920105928),
    Task("Forced", "FNS-KF", "0c38465ba9159c5146af5a0c5c054a3b524839e5", 1667, 21, 2, 7, 4591063371),
    Task("Shock", "CE-RM", "e7b69d8dd998505b7a0226cf07888b45007b1f3b", 630, 21, 5, 7, 4336203627),
    Task("Gravity", "GCE-RT", "e30f78603ce765ee0cede828ec6c7dea4fc0b274", 630, 11, 6, 2, 2725520571),
)
PANELS = tuple(d.panel for d in TASKS)
COUNT = 96
COUNTS = UNITS = (COUNT,)*4
WINDOWS = (COUNT*15,)*4
ORIGIN = "c7f13b4b544ca5f775eefc820e797e7c0998409bdb5207f4a6ab15117ba74b18"


def windows(a):
    assert a.shape == (7,128,128) and np.isfinite(a).all()
    clock = np.arange(7, dtype="d")
    def parts():
        for pitch, pos in ((1,(32,96)), (3,(64,))):
            centers = list(itertools.product(pos, repeat=2))
            for j in range(3):
                yield hd.extract(a[j:j+5], clock[j:j+5], centers, pitch, pitch)
    out = hd.merge(parts())
    assert len(out["y"]) == 15 and (out["dt"] == 1).all()
    return out


def identity(d, row):
    # Include the dataset path, since all four archives use the same basename.
    prefix = d.url.split("/resolve/")[0]
    return ("pdegym", prefix + "/" + d.url.rsplit("/",1)[-1], int(row))


def fixed_at(i, d):
    assert 0 <= i < COUNT
    assert d.offset in (0,96)
    return d.rows - COUNT - d.offset + i


def prior(home, previous, public, private):
    from . import census_data as c, origin_data as o
    seen, items, blocks, sources = hs.history(previous, True)
    c.extend(home/"split54a", public, private)(seen, items, blocks, sources)
    for folder, key in (("split53a",o.lineage.H53), ("split55a",o.PRIOR),
                        ("split56a",o.PATH_HASH), ("split57a",ORIGIN)):
        path = home/folder
        assert ar.stamp(path/"manifest.json") == key
        for p, m in ar.get(path/"manifest.json")["panels"].items():
            f = path/(p+"Sources.json")
            assert ar.stamp(f) == m["provenance"]
            rows = ar.get(f)
            assert len(rows) == m["records"]
            for r in rows:
                q = r["info"]
                seen.add(q["initial"])
                items.add(hs.identity(q, True))
                blocks.add(q["block"])
                assert "camlab-ethz" not in q.get("url","")
            sources[folder+"/"+p] = dict(sha=ar.stamp(f),records=len(rows))
    assert not any(x and x[0]=="file" and "solution_1.nc" in x[1] for x in items)
    return seen, items, blocks, sources


def partition(home, previous, public, private, tag='58a',audit_dir='split58a',offset=0):
    from dataclasses import replace
    assert (tag,audit_dir,offset) in (('58a','split58a',0),('59g','snapshot59a',96))
    history = prior(home, previous, public, private)
    keys = ("initial","id","block")
    hashes = {k:len(s) for k,s in zip(keys,history)}
    allkeys = {k:[] for k in keys}
    root = home/("field"+tag)
    pilot, options, answers = (home/(s+tag) for s in ("pilot","extra","answer"))
    audit = home/audit_dir
    record, pilots = {}, {}
    for task in TASKS:
        d = replace(task,offset=offset)
        p = d.panel
        h = ar.stamp(root/"headers"/(p+".json"))
        rows, data = [], []
        for i in range(COUNT):
            r = ar.get(root/"proof"/f"{p}{i}.json")
            q = r["info"]
            assert (r["panel"],r["unit"],r["index"],r["n"]) == (p,i,i,15)
            assert (q["url"],q["head"],q["row"],q["first"]) == (d.url,h,fixed_at(i,d),d.first)
            assert len(q["chunks"]) == 8 and len(q["initial"]) == len(q["block"]) == 64
            x = ar.load(root/"records"/f"{p}{i}.npz",r["record"])
            assert x["y"].shape == (15,16) and all(len(v)==15 and np.isfinite(v).all() for v in x.values())
            for k, v in (("unit",i),("record",i),("row",q["row"])):
                x[k] = np.full(15,v,dtype="i2")
            rows.append(r)
            data.append(x)
        x = hd.merge(data)
        assert len(x["y"]) == COUNT*15 and np.array_equal(np.unique(x["unit"]),np.arange(COUNT))
        dup = {}
        for k, old in zip(keys,history):
            values = [identity(d,r["info"]["row"]) if k=="id" else r["info"][k] for r in rows]
            dup[k] = dict(distinct=len(set(values)),prior=sum(a in old for a in values),
                          max=max(Counter(values).values()))
            allkeys[k].extend(values)
        a,b = hs.separate(x.pop("pool"),x["dt"])
        fn = p+".npz"
        pilots[p] = ar.pack(pilot/fn,x=a)
        src = audit/(p+"Sources.json")
        ar.put(src,rows)
        record[p] = dict(pilot=pilots[p],extra=ar.pack(options/fn,x=b),answer=ar.pack(answers/fn,**x),
                         records=COUNT,units=COUNT,windows=15*COUNT,clock_error=0.,duplicates=dup,
                         provenance=ar.stamp(src))
        print(p,dup,flush=True)
    collisions = {k:len(v)-len(set(v)) for k,v in allkeys.items()}
    ok = not any(collisions.values()) and not any(t["prior"] for m in record.values() for t in m["duplicates"].values())
    ar.put(pilot/"pilot.json",pilots)
    ar.put(audit/"manifest.json",dict(panels=record,eligible=ok,prior=hashes,collisions=collisions,
                                     pilot=ar.stamp(pilot/"pilot.json"),sources=history[-1]))
    print("split",ar.stamp(audit/"manifest.json"),ok,hashes,collisions,flush=True)


def leaf(d, header, lookup):
    """Read the v1 chunk B-tree for only the prescribed coordinate interval.

    These four NetCDF/HDF5 arrays use contiguous uncompressed frames and 64-bit
    offsets. Reject any format change. Verify the returned byte locations by an
    independent HDF5 read before accepting values.
    """
    import struct
    rank = len(d.shape)
    unit = 65536*d.channels
    rows = 64
    width = 8*(rank+2)
    stride = width + 8
    total = 24 + rows*stride + width
    root = header.index(b"TREE\x01")
    assert root == (6888 if rank==4 else 7515)
    lower = (fixed_at(0,d),0)
    upper = (d.rows-d.offset,0)
    found = {}

    def node(b, depth):
        assert len(b) == total and b[:6] == b"TREE\x01" + bytes([depth])
        n = struct.unpack_from("<H",b,6)[0]
        assert 0 < n <= rows
        def row(i):
            off = 24+i*stride
            size, mask, a, t = struct.unpack_from("<IIQQ",b,off)
            return size,mask,(a,t)
        for i in range(n):
            size, mask, key = row(i)
            assert mask==0 and size==unit
            stop = row(i+1)[2]
            off = struct.unpack_from("<Q",b,24+i*stride+width)[0]
            assert key[1] < d.steps
            if key>=upper or (i+1<n and stop<=lower):
                continue
            if depth:
                # The last separator may be a sentinel in the rightmost node.
                if stop<=lower and stop>key:
                    continue
                node(lookup(off,total),depth-1)
            elif key>=lower and key[1] in d.times:
                assert key not in found and 0<off<=d.size-unit
                found[key]=off

    node(header[root:root+total],2)
    assert set(found) == {(fixed_at(i,d),t) for i in range(COUNT) for t in d.times}, len(found)
    offsets = sorted(found.values())
    assert all(b>=a+unit for a,b in zip(offsets,offsets[1:]))
    return found


def meta(root,d):
    path = root/"headers"/(d.panel+".json")
    if path.exists():
        return check_index(root,d)
    data = {}
    def get(pos,n):
        name = str(pos)+"_"+str(n)
        f = root/"index"/d.panel/(name+".dat")
        if not f.exists():
            ar.write(f,hd.read(d,pos,n))
        raw = f.read_bytes()
        assert len(raw)==n
        data[name]=ar.sha(raw)
        return raw
    h = get(0,65536)
    index = leaf(d,h,get)
    ar.put(path,dict(url=d.url,shape=d.shape,meta=data,
                     offsets=[[index[fixed_at(i,d),t] for t in d.times] for i in range(COUNT)]))
    return check_index(root,d)


def check_index(root,d):
    path = root/"headers"/(d.panel+".json")
    values = ar.get(path)
    assert values["url"]==d.url and tuple(values["shape"])==d.shape
    data = {}
    for name,digest in values["meta"].items():
        pos,n=map(int,name.split("_"))
        f = root/"index"/d.panel/(name+".dat")
        b = f.read_bytes()
        assert ar.sha(b)==digest and len(b)==n
        data[pos]=b
    index = leaf(d,data[0],lambda pos,n:data[pos])
    assert values["offsets"]==[[index[fixed_at(i,d),t] for t in d.times] for i in range(COUNT)]
    return data,values["offsets"],ar.stamp(path)


class Bytes(io.RawIOBase):
    """Only verified metadata and the eight requested complete chunks are addressable."""
    def __init__(self,size,data):
        self.size=size
        self.data=data
        self.pos=0

    def readable(self):
        return True

    def seekable(self):
        return True

    def seek(self,offset,whence=0):
        self.pos=(0,self.pos,self.size)[whence]+offset
        return self.pos

    def tell(self):
        return self.pos

    def readinto(self,dest):
        pos=self.pos
        n=len(dest)
        if pos in self.data and len(self.data[pos])>=n:
            dest[:]=self.data[pos][:n]
        else:
            for start,buf in self.data.items():
                if start<=pos and pos+n<=start+len(buf):
                    dest[:]=buf[pos-start:pos-start+n]
                    break
            else:
                raise ValueError(("unregistered read",pos,n))
        self.pos+=n
        return n


def regions(positions,unit):
    # Adjacent chunks and the small interleaved index intervals only.
    begin = None
    for pos in sorted(positions):
        if begin is None:
            begin=pos
        elif pos-last>unit+40000 or pos+unit-begin>2097152:
            yield begin,last+unit-begin
            begin=pos
        last=pos
    if begin is not None:
        yield begin,last+unit-begin


def acquire(d,positions,cache=None):
    size=65536*d.channels
    data={}
    reads=[]
    for pos,n in regions(positions,size):
        f = cache/(str(pos)+"_"+str(n)+".dat") if cache else None
        if f is not None and f.is_file():
            b = f.read_bytes()
        else:
            b=hd.read(d,pos,n,retries=3)
            if f is not None:
                ar.write(f,b)
        assert len(b)==n
        reads.append([pos,n,ar.sha(b)])
        for start in positions:
            if pos<=start and start+size<=pos+n:
                assert start not in data
                data[start]=b[start-pos:start-pos+size]
    assert len(data)==8
    return data,reads


def capture(root,d,i,indices):
    if hd.exists(root,d.panel,i):
        return
    j=fixed_at(i,d)
    info, offsets, head = indices
    positions=offsets[i]
    fields, ranges = acquire(d,positions,root/'bytes'/d.panel)
    chunks=[]
    frames=[]
    with h5py.File(Bytes(d.size,{**info,**fields}),"r") as f:
        a=f["solution"]
        assert a.shape==d.shape and a.chunks==(1,1)+d.shape[2:]
        assert a.dtype.str=="<f4" and a.compression is None and not a.shuffle and not a.fletcher32
        for t,pos in zip(d.times,positions):
            v=a[j,t]
            assert fields[pos]==v.tobytes() and np.isfinite(v).all()
            chunks.append([t,pos,len(fields[pos]),ar.sha(fields[pos])])
            frames.append(v.reshape(-1,128,128)[0])
    a=np.stack(frames)
    hd.save(root,d.panel,i,i,dict(url=d.url,row=j,first=d.first,head=head,
            initial=ar.sha(a[0].tobytes()),block=ar.sha(a[1:].tobytes()),chunks=chunks,ranges=ranges),
            windows(a[1:]))


def retrieve(root,slot,offset=0):
    from dataclasses import replace
    assert slot in (0,1)
    for task in TASKS[slot::2]:
        d=replace(task,offset=offset)
        index=meta(root,d)
        print("index",d.panel,len(index[0]),index[2],flush=True)
        capture(root,d,0,index)
        print("validated first row",d.panel,flush=True)
        todo=list(range(1,COUNT))
        for attempt in range(4):
            failed=[]
            with ThreadPoolExecutor(5) as pool:
                pending={pool.submit(capture,root,d,i,index):i for i in todo}
                for m,u in enumerate(as_completed(pending),1):
                    try:u.result()
                    except Exception as e:
                        failed.append(pending[u])
                        if len(failed)<=2:
                            print("row",pending[u],type(e).__name__,str(e)[:100],flush=True)
                    if m%16==0:print("progress",d.panel,attempt,m,len(todo),len(failed),flush=True)
            if not failed:break
            todo=failed
        if failed:raise RuntimeError((d.panel,len(failed)))
        print("done",d.panel,flush=True)
    print("end",slot,flush=True)


if __name__=="__main__":
    mode,folder,*rest=sys.argv[1:]
    base=Path(folder)
    if mode=="retrieve":
        retrieve(base/"field58a",int(rest[0]))
    elif mode=="split":
        partition(base,*map(Path,rest))
    else:
        raise ValueError(mode)
