"""Read selected square-cell convection snapshots from the public archive.

Read the ZIP64 directory, verify interior HDF5 layout on a complete member,
then fetch only contiguous temperature bytes for registered archive frames.
Do not extract archive paths. Use only sanitized integer identifiers locally.
"""
import concurrent.futures as cf
import io,zlib,math,struct,re,zipfile,sys,json
from pathlib import Path
import h5py,requests,numpy as np
from observatory.h15.ranges import sha,npfile,read,write,request,put
from ident import panels,crossfield
from observatory.h16 import cases
REPO="MohitAndSahu/Rayleigh_Benard_convection"
REV="c957223ce4a0e1661d155939c471ebbedb55ac24"
URL="https://huggingface.co/datasets/"+REPO+"/resolve/"+REV+"/dataset/"
LAGS=(24,16,8,4,3,2,1,0)
# Fixed archive-index times. Do not count the windows in a run as independent.
CUTOFF=tuple(range(2050,19000,800))
def inventory(root):
    p=root/"confined"/"inventory.json"
    if p.exists():return json.loads(p.read_bytes())
    url="https://huggingface.co/api/datasets/"+REPO+"/tree/"+REV+"/dataset"
    q=requests.get(url,timeout=20)
    q.raise_for_status()
    entries={v["path"].split("/")[-1][:-4]:v["size"]for v in q.json()if v["path"].endswith(".zip")}
    if len(entries)!=22:raise ValueError("inventory")
    write(p,entries)
    return dict(sorted(entries.items()))

def listing(root,name,total):
    p=root/"confined"/"index"/(name+".json")
    if p.exists():return json.loads(p.read_bytes())
    if not re.fullmatch(r"RB_[0-9.e]+_[0-9.]+",name):raise ValueError("unsafe name")
    url=URL+name+".zip"
    b=request(url,total-65536,65536,total)[0]
    loc=b.rfind(b"PK\x06\x06")
    if loc<0:raise ValueError("ZIP64")
    end=struct.unpack_from("<4sQHHIIQQQQ",b,loc)
    n,size,start=end[-3:]
    if size>8*2**20 or size+start!=total-len(b)+loc:raise ValueError("zip index")
    central=b"".join(request(url,start+k,min(2**21,size-k),total)[0]for k in range(0,size,2**21))
    entries={}
    positions=[start]
    with zipfile.ZipFile(io.BytesIO(central+b[loc:]))as f:
        if n!=len(f.infolist()):raise ValueError("directory")
        for v in f.infolist():
            positions.append(start+v.header_offset)
            if v.is_dir() or v.filename.split("/")[-1]=="final.h5":continue
            m=re.search(r"sol_(\d+)_([0-9.e+-]+)\.(?:h5|hdf5)$",v.filename)
            if not m or v.compress_type!=0 or v.flag_bits&(1|8):raise ValueError(("unsupported",v.filename[:55]))
            i=int(m.group(1))
            if i in entries:raise ValueError("duplicate")
            entries[i]=[start+v.header_offset,len(v.filename.encode("utf-8")),v.file_size,v.CRC,float(m.group(2))]
    p0=min(entries)
    c,l,length,crc,ts=entries[p0]
    raw=request(url,c,length+256,total)[0]
    name_len,extra=struct.unpack_from("<HH",raw,26)
    if name_len!=l or raw[:4]!=b"PK\x03\x04":raise ValueError("header")
    h=30+name_len+extra
    d=raw[h:h+length]
    if zlib.crc32(d)!=crc:raise ValueError("CRC")
    with h5py.File(io.BytesIO(d),"r")as ds:
        a=ds["temp"]
        if a.shape!=(258,258)or a.dtype.str!="<f4"or a.chunks:raise ValueError("nonuniform temperature")
        temp=a.id.get_offset()
        stored_time=float(ds["time"][()])
        if abs(stored_time-ts)>.00006:raise ValueError("misaligned clock")
    # Every member but the last is immediately followed by another header.
    bypos=sorted(entries.values())
    positions.sort()
    stop=dict(zip(positions,positions[1:]))
    offsets={}
    for j,(v,l,length,crc,ts)in enumerate(bypos):
        high=stop[v]
        header=high-length-v
        if header<30+l or header>l+300:raise ValueError("entry alignment")
        offsets[v]=v+header
    table={str(i):[offsets[r[0]],r[2],r[3],r[4]]for i,r in entries.items()}
    if any(r[2]!=len(d)for r in entries.values()):raise ValueError("heterogeneous archive")
    out=dict(name=name,length=total,first=p0,layout=sha(d[:2048]),temp=temp,records=table,
             total=len(entries),directory=sha(central),revision=REV)
    write(p,out)
    return out

def audit(root,workers=4):
    items=inventory(root)
    with cf.ThreadPoolExecutor(workers)as pool:
        jobs={pool.submit(listing,root,k,n):k for k,n in items.items()}
        for fut in cf.as_completed(jobs):
            try:
                t=fut.result()
                ids=sorted(map(int,t["records"]))
                intervals=np.diff([t["records"][str(i)][-1]for i in ids])
                print(t["name"],t["temp"],len(ids),ids[0],ids[-1],
                      np.quantile(intervals,[.01,.5,.99]),flush=True)
            except Exception as e:print("ERROR",jobs[fut],str(e)[:135],flush=True)


def record(meta,k):
    # This archive stores the scalar timestamp at the end of each member.
    # The filename rounds several adjacent timestamps to identical values.
    name=meta["name"]
    base,n,crc,rounded=meta["records"][str(k)]
    off=meta["temp"]
    if n!=1065012 or off!=534560:raise ValueError("member layout")
    url=URL+name+".zip"
    raw=request(url,base+off,n-off,meta["length"])[0]
    temp=np.frombuffer(raw,dtype="<f4",count=258*258).reshape(258,258)
    t=float(np.frombuffer(raw[-4:],dtype="<f4")[0])
    if not np.isfinite(t) or abs(t-rounded)>.00006:raise ValueError("time")
    if not np.isfinite(temp).all() or not (np.allclose(temp[0],1.) and np.allclose(temp[-1],0.)):
        raise ValueError("orientation check")
    if not np.allclose(temp[:,0],temp[:,1])or not np.allclose(temp[:,-1],temp[:,-2]):
        raise ValueError("insulation check")
    return temp[1:-1,1:-1].T.copy(),t,sha(raw)

def window(root,meta,end):
    label=meta["name"]+"_"+str(end)
    out=root/"confined"
    file=out/"proof"/(label+".json")
    if file.exists():return
    a=[];t=[];pin=[]
    for k in (end-q for q in (*LAGS,-1,-2)):
        b,v,h=record(meta,k)
        a.append(b)
        t.append(v)
        pin.append([k,h])
    if not (np.diff(t)>0).all():raise ValueError("clock order")
    x=crossfield._exterior(np.stack(a[:-2])).astype("f4")
    y=panels.coarsen(np.stack(a[-2:]))[:,8:12,8:12].astype("f4")
    inp=out/"cache"/(label+".npz")
    ans=out/"reference"/(label+".npz")
    npfile(inp,x=x,lag=LAGS,t=t[:-2])
    npfile(ans,y=(y[1]-y[0]).reshape(16),time=t)
    write(file,dict(name=meta["name"],directory=meta["directory"],position=end,
           input=sha(inp.read_bytes()),response=sha(ans.read_bytes()),frames=pin))

def download(root,workers=6,limit=None):
    entries=inventory(root)
    items={name:listing(root,name,size)for name,size in entries.items()}
    jobs=[(name,end)for end in CUTOFF for name in sorted(items)]
    failures=[]
    with cf.ThreadPoolExecutor(workers)as pool:
        running={pool.submit(window,root,items[name],end):(name,end)for name,end in jobs[:limit]}
        for j,f in enumerate(cf.as_completed(running)):
            try:f.result()
            except Exception as e:
                failures.append(running[f])
                print("ERROR",running[f],str(e)[:110],flush=True)
            if (j+1)%10==0:print("confined",j+1,"of",len(running),"errors",len(failures),flush=True)
    if failures:raise ValueError(("failed requests",len(failures)))
    print("WINDOWS COMPLETE",len(running),flush=True)

if __name__=="__main__":
    root=Path(sys.argv[1])
    if len(sys.argv)==2:audit(root)
    else:download(root,*map(int,sys.argv[2:]))
