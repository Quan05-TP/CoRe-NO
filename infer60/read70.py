"""Parse the test geometry tensor release without running any serialized object."""
from pathlib import Path
import struct,zlib,io,zipfile,pickletools
import numpy as np

PART=1<<30
NAMES=("Testing_split.z01","Testing_split.z02","Testing_split.zip")
PREFIX="Testing/0256x0256/simdata_ref_a_xclower="
LEVEL=("0.22","0.78")
FRAME=tuple(range(5,3601,5))


def directory(root):
    files=[root/n for n in NAMES]
    with files[-1].open("rb")as f:
        f.seek(-22,2)
        buf=struct.unpack("<4s4H2IH",f.read(22))
        assert buf[:5]==(b"PK\x05\x06",2,2,2887,2887)
        f.seek(buf[6])
        table={}
        for _ in range(buf[4]):
            c=struct.unpack("<4s6H3I5H2I",f.read(46))
            assert c[0]==b"PK\x01\x02" and c[13]in range(3)
            name=f.read(c[10]).decode("utf8")
            f.seek(c[11]+c[12],1)
            if name.startswith(PREFIX)and name.endswith(".pt"):
                assert name not in table and c[3]&1==0 and c[4]==8
                assert 0<c[8]<3000000 and 0<c[9]<3000000
                table[name]=(c[13]*PART+c[-1],c[7],c[8],c[9])
    assert len(table)==1440
    assert all((root/n).stat().st_size==PART for n in NAMES[:2])
    return table


def read(root,at,n):
    result=[]
    while n:
        disk,off=divmod(at,PART)
        count=min(n,PART-off)
        with (root/NAMES[disk]).open("rb")as f:
            f.seek(off)
            data=f.read(count)
        assert len(data)==count
        result.append(data)
        at+=count
        n-=count
    return b"".join(result)


def tensor(root,table,name):
    off,crc,compressed,expected=table[name]
    head=struct.unpack("<4s5H3I2H",read(root,off,30))
    assert head[0]==b"PK\x03\x04"and head[3]==8 and head[2]&1==0
    assert read(root,off+30,head[-2]).decode()==name
    body=read(root,off+30+sum(head[-2:]),compressed)
    dc=zlib.decompressobj(-15)
    raw=dc.decompress(body,expected+1)
    assert dc.eof and not dc.unused_data and zlib.crc32(raw)==crc and len(raw)==expected
    with zipfile.ZipFile(io.BytesIO(raw))as z:
        assert z.getinfo("archive/data/0").file_size==2097152
        assert z.getinfo("archive/data.pkl").file_size<4096
        assert len(z.namelist())==len(set(z.namelist()))
        meta=z.read("archive/data.pkl")
        # Only examine the schema. Never unpickle anything or use torch.load.
        info=[x for op,x,_ in pickletools.genops(meta)if op.name in
              ("BINUNICODE","GLOBAL","BININT1","BININT2","BININT")]
        assert info[:14]==["frame","torch._utils _rebuild_tensor_v2","storage","torch DoubleStorage",
            "0","cpu",262144,0,4,256,256,65536,256,1]
        t=np.frombuffer(z.read("archive/data/0"),"<f8").reshape(4,256,256)[0]
        assert np.isfinite(t).all()
        return t.astype("<f4")


def cases(root):
    table=directory(root)
    for label in LEVEL:
        names=[PREFIX+label+"/frame_%05d.pt"%j for j in FRAME]
        yield label,np.stack([tensor(root,table,n)for n in names])
