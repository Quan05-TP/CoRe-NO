"""H69. Pin members on the compute cluster. Never deserialize remote objects."""
from pathlib import Path
import io,sys,re,struct,zipfile,zlib,time
import numpy as np
import requests
from reach53 import archive as ar
from .vault68 import read_part,reserve

BLOCK=32*1024*1024

ROOT="reserve69a"
HUB=("hf-mirror.com","huggingface.co")
RD="DabbyOWL/PDE_Inverse_Problem_Benchmarking"
RX="98b5332fef39da6b9d110a7f62702499ff913a14"
FOLDER="reaction-diffusion-2d-k/out_of_distribution_k_extreme"
VORTEX=("thuerey-group/ReViT","082e76a260fbae4da0cf5564c1e6d72d5573f3e0","KF2D/test_V.npy",
    2469888128,"6abf640f568c046a26feefd8b1628a3f7fd583ef137ce8b30e6884b0801e8603")
RECORD="https://zenodo.org/records/20137530/files/"
RELEASE={"wave.zip":(24156643360,("871276956","871283191")),
         "heat_part_1.zip":(24019832142,("870853852","870855125")),
         "heat_part_2.zip":(24017513304,("870886384","870887659"))}
SIZE=2000*128*128*4
PANELS=("Wave","Heat","Reaction","Vortex")
MAX=256*1024


def rank(v):return ar.sha(v.encode("utf8"))


def pin_rd():
    path="/api/datasets/"+RD+"/tree/"+RX+"/"+FOLDER
    pages=[]
    for host in HUB+HUB:
        url="https://"+host+path+"?limit=1000"
        pages=[]
        try:
            for i in range(100):
                assert url.startswith("https://"+host+path+"?")
                r=requests.get(url,timeout=(12,45))
                if r.status_code==429:
                    wait=max(90,int(r.headers.get("Retry-After","90")))
                    print("API rate limit",host,wait,flush=True)
                    time.sleep(wait)
                    meta=requests.get("https://"+host+"/api/datasets/"+RD+
                        "/revision/"+RX+"?blobs=true",timeout=(20,90))
                    meta.raise_for_status()
                    obj=meta.json()
                    assert obj["sha"]==RX
                    alt=[dict(path=v["rfilename"],size=v["size"],lfs=dict(oid=v["lfs"]["sha256"]))
                        for v in obj["siblings"]if v["rfilename"].startswith(FOLDER+"/")
                        and v["rfilename"].endswith(".h5")]
                    assert len(alt)>=12
                    pages=alt
                    url=None
                    break
                r.raise_for_status()
                pages.extend(r.json())
                url=r.links.get("next",{}).get("url")
                if not url:break
                url=url.replace("https://huggingface.co/","https://"+host+"/",1)
            assert not url and len(pages)>=12
            break
        except (requests.RequestException,ValueError,KeyError,AssertionError) as e:
            print("listing",type(e).__name__,flush=True)
            pages=[]
    assert len(pages)>=12
    data={}
    for entry in pages:
        name=entry["path"]
        if not name.endswith(".h5"):continue
        assert re.fullmatch(FOLDER+r"/[0-9a-zA-Z._=-]+\.h5",name)
        assert name not in data and 0<entry["size"]<200_000_000
        oid=entry["lfs"]["oid"]
        assert re.fullmatch("[0-9a-f]{64}",oid)
        data[name]=(entry["size"],oid)
    assert len(data)>=12
    names=sorted(sorted(data,key=rank)[:12])
    return dict(n=len(data),all=rank("\n".join(sorted(data))),values=[[RD,RX,k,*data[k]]for k in names])


def pin_zip(root,name):
    url=RECORD+name+"?download=1"
    z,operators=RELEASE[name]
    raw=read_part([url],z-MAX,z,z)
    ar.write(root/(name+".tail"),raw)
    with zipfile.ZipFile(io.BytesIO(raw))as f:
        members={k:[]for k in operators}
        for v in f.infolist():
            if not re.fullmatch(r"[a-z_0-9]+/[0-9]+/[0-9]+\.pt",v.filename):continue
            _,k,unit=v.filename.split("/")
            assert k in members and SIZE<=v.file_size<SIZE+8192
            assert 0<v.compress_size<=v.file_size and v.compress_type==8 and not v.flag_bits&1
            h=v.header_offset+z-MAX
            assert 0<=h<h+v.compress_size<z
            members[k].append(dict(file=k+"_"+unit,op=k,archive=name,member=v.filename,
                      header=h,size=v.file_size,compressed=v.compress_size,crc=v.CRC))
        out=[]
        for k in operators:
            assert len(members[k])==len({r["file"]for r in members[k]})==100
            out.extend(sorted(members[k],key=lambda r:r["file"])[::10])
        assert len(out)==20
        index=raw[f.start_dir:]
        return dict(archive=name,central=ar.sha(index),tail=ar.sha(raw),members=out)


def checked_tensor(raw):
    """Accept a literal contiguous f32 tensor representation, never invoke pickle."""
    with zipfile.ZipFile(io.BytesIO(raw))as f:
        names=f.namelist()
        assert len(set(names))==len(names)<=12
        names0=[k for k in names if k.endswith("/data/0")]
        assert len(names0)==1
        key=names0[0]
        folder=key[:-6]
        assert re.fullmatch(r"[a-zA-Z_0-9]+/",folder)
        assert f.getinfo(key).file_size==SIZE and f.getinfo(key).compress_type==0
        for k in names:
            assert k.startswith(folder)
            if k!=key:assert f.getinfo(k).file_size<=4096
        if folder+"byteorder"in names:assert f.read(folder+"byteorder")==b"little"
        metadata=f.read(folder+"data.pkl")
        # Exact byte match for a contiguous, offset-zero FloatStorage with
        # shape (2000,128,128), stride (16384,128,1), and no gradients.
        expected=(b"\x80\x02ctorch._utils\n_rebuild_tensor_v2\nq\x00((X\x07\x00\x00\x00storageq\x01"
                  b"ctorch\nFloatStorage\nq\x02X\x01\x00\x00\x000q\x03X\x03\x00\x00\x00cpuq\x04"
                  b"J\x00\x00\xf4\x01tq\x05QK\x00M\xd0\x07K\x80K\x80\x87q\x06M\x00@K\x80K\x01\x87"
                  b"q\x07\x89ccollections\nOrderedDict\nq\x08)Rq\ttq\nRq\x0b.")
        assert metadata==expected
        return np.frombuffer(f.read(key),dtype="<f4").reshape(2000,128,128)


def fetch_member(root,row):
    name=row["archive"]
    url=RECORD+name+"?download=1"
    z=RELEASE[name][0]
    file=root/row["file"]
    if not file.exists():
        h=row["header"]
        v=read_part([url],h,h+512,z)
        assert v[:4]==b"PK\x03\x04" and struct.unpack_from("<H",v,8)[0]==8
        i,j=struct.unpack_from("<HH",v,26)
        assert v[30:30+i]==row["member"].encode("ascii")
        first=h+30+i+j
        cnt=row["compressed"]
        part=file.with_suffix(".stream")
        pos=part.stat().st_size if part.exists()else 0
        assert pos==cnt or (pos<cnt and pos%BLOCK==0)
        with part.open("ab")as out:
            for off in range(pos,cnt,BLOCK):
                b=read_part([url],first+off,first+min(off+BLOCK,cnt),z)
                assert out.tell()==off
                out.write(b)
                out.flush()
        v=zlib.decompressobj(-15)
        raw=v.decompress(part.read_bytes(),row["size"]+1)
        assert v.eof and not (v.unused_data or v.unconsumed_tail)
        assert len(raw)==row["size"] and zlib.crc32(raw)==row["crc"]
        checked_tensor(raw)
        ar.write(file,raw)
        part.unlink()
    else:
        raw=file.read_bytes()
        assert len(raw)==row["size"] and zlib.crc32(raw)==row["crc"]
        checked_tensor(raw)
    print("stored",row["member"],len(raw),flush=True)
    return dict(**row,sha256=ar.sha(raw))


def pin(root,p):
    if p=="Vortex":return dict(values=[VORTEX])
    if p=="Reaction":return pin_rd()
    return {name:pin_zip(root,name)for name in RELEASE if name.startswith(p.lower())}


def run(home,p,threads=2):
    from concurrent.futures import ThreadPoolExecutor
    assert p in PANELS
    d=home/ROOT
    root=d/p
    root.mkdir(parents=True,exist_ok=True)
    path=d/(p+"_index.json")
    if not path.exists():ar.put(path,pin(root,p))
    q=ar.get(path)
    print("pinned",p,ar.stamp(path),q.get("n"),flush=True)
    if "values"in q:
        def worker(v):
            repo,rev,name,size,sha=v
            urls=["https://"+h+"/datasets/"+repo+"/resolve/"+rev+"/"+name for h in HUB]
            return reserve(root,name.rsplit("/",1)[-1],urls,size,sha)
        cases=q["values"]
    else:
        def worker(v):return fetch_member(root,v)
        cases=[v for name in sorted(q)for v in q[name]["members"]]
    assert len(cases)==dict(Vortex=1,Reaction=12,Heat=40,Wave=20)[p]
    with ThreadPoolExecutor(max_workers=threads)as pool:
        result=list(pool.map(worker,cases))
    ar.put(d/(p+".json"),result)
    print("end",p,len(result),ar.stamp(d/(p+".json")),flush=True)


if __name__=="__main__":
    root,p=sys.argv[1:3]
    run(Path(root),p,int(sys.argv[3])if len(sys.argv)>3 else 2)
