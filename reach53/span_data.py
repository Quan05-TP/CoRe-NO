"""Predeclared time-purchase test. Split public, controlled and answer files."""
from dataclasses import dataclass
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
from collections import Counter
import sys
import numpy as np
import h5py
from .archive import get,put,pack,sha,stamp
from .curate import Header,request,A,S
from .geometry import CORE
from .span import LAYOUTS
from .overlap import prior_hashes

SMOKE=tuple("""144407_0.39216 198110_0.47113 238934_0.31053 296523_0.33062
337493_0.40179 391555_0.29853 392120_0.33597 415474_0.45307 431852_0.31279
452345_0.47992 471751_0.30216 540988_0.28293 600890_0.42374 61849_0.32323
646144_0.48085 795228_0.31593 806539_0.33890 891693_0.23412 950747_0.24621""".split())
THERMAL=("https://huggingface.co/datasets/polymathic-ai/rayleigh_benard/resolve/"
         "10e143ebedae8a9b1c699b95d5b1eb8feaae09b5/data/train/rayleigh_benard_Rayleigh_")
PANELS=("Jump","Smoke","Shear","Thermal")
GRIDS=dict(Jump=(256,256),Smoke=(128,128),Shear=(256,512),Thermal=(512,128))


@dataclass(frozen=True)
class File:
    panel:str
    index:int
    url:str
    key:str
    total:int
    offset:int
    rows:int
    samples:int
    first:int
    dtype:str="<f4"

    @property
    def frame(self):
        return int(np.prod(GRIDS[self.panel])*np.dtype(self.dtype).itemsize)

    @property
    def outside(self):
        return self.offset+self.frame*self.rows*self.samples

    def proof(self,root):
        return root/"headers"/f"{self.panel}{self.index}.json"


def inventory():
    from subspace.external import GROUPS,plan,PREFIX
    yield File("Jump",13,A.url("discontinuous",13,"train"),
               "t0_fields/pressure",8111783936,50331648,100,102,44),list(range(100))
    for i,key in enumerate(SMOKE):
        yield File("Smoke",i,S.BASE+"NavierStokes2D_valid_"+key+".h5",
                   "valid/u",704729352,5384,32,56,25,"<f8"),list(range(8))
    prior=set(plan())
    for i,g in enumerate(GROUPS):
        rest=[j for j in range(4) if (g,j) not in prior]
        assert rest
        yield File("Shear",i,PREFIX+g+".hdf5","t0_fields/tracer",
                   1694498816,436207616,4,200,50),rest
    keys=[a+"_Prandtl_"+b for a in ("1e6","1e7","1e8","1e9","1e10")
          for b in ("1","2","5","10","1e-1","2e-1","5e-1")]
    for i,k in enumerate(keys):
        yield File("Thermal",i,THERMAL+k+".hdf5","t0_fields/buoyancy",
                   8405385216,16777216,40,200,94),[0,1]


def header(root,f):
    if f.proof(root).exists():
        assert get(f.proof(root))["file"]==vars(f)
        return
    stream=Header(f)
    with h5py.File(stream,"r",page_buf_size=0) as h:
        v=h[f.key]
        assert v.shape==(f.rows,f.samples,*GRIDS[f.panel])
        assert v.id.get_offset()==f.offset and v.dtype.str==f.dtype and not v.chunks
        if f.panel=="Smoke":
            t=h["valid/t"][:]
            assert np.all(t==t[:1])
            t=t[0]
            b=h["valid/buo_y"][:]
            assert (b==b.flat[0]).all() and round(float(b.flat[0]),5)==float(SMOKE[f.index].split("_")[-1])
        else:t=h["dimensions/time"][:]
        assert t.shape==(f.samples,) and np.all(np.diff(t)>0)
    put(f.proof(root),dict(file=vars(f),clock=t.tolist(),head=sha(stream.head),
                          ranges=[[s,n,sha(b)] for (s,n),b in sorted(stream.blobs.items())]))


def centers(name):
    for p in (1,3):
        def loc(e):
            return (e//2,) if 18*p>e//4 else (e//4,3*e//4)
        n,m=GRIDS[name]
        for i in loc(n):
            for j in loc(m):
                yield p,np.array([i,j])


def windows(name,z,t):
    assert z.shape==(7,*GRIDS[name]) and t.shape==(7,)
    for p,c in centers(name):
        ij=c+p*np.asarray(CORE)
        diff=z[-1,ij[:,0],ij[:,1]]-z[-2,ij[:,0],ij[:,1]]
        for j,layout in enumerate(LAYOUTS):
            xy=c+p*layout.xy()
            assert np.min(xy)>=0 and np.all(xy<np.asarray(GRIDS[name]))
            q=z[:,xy[:,0],xy[:,1]]
            yield p,j,q[-2:],q[:5][::-1],t,diff


def tag(f,j):
    return f"{f.panel}{f.index:03d}_{j:03d}"


def pull(root,f,j):
    key=tag(f,j)
    file=root/"proof"/(key+".json")
    record=root/"cache"/(key+".npz")
    if file.exists():
        prev=get(file)
        assert prev["sha"]==stamp(record) and prev["url"]==f.url and prev["row"]==j
        return
    meta=get(f.proof(root))
    assert meta["file"]==vars(f)
    base=f.offset+j*f.frame*f.samples
    def part(first,count):
        try:return request(f.url,base+f.frame*first,count*f.frame,f.total,tries=4)[0]
        except OSError:
            if count==1:raise
            n=count//2
            return part(first,n)+part(first+n,count-n)
    initial=sha(part(0,1))
    buf=part(f.first,7)
    x=np.frombuffer(buf,f.dtype).reshape(7,*GRIDS[f.panel])
    t=np.asarray(meta["clock"][f.first:f.first+7],np.float64)
    d={n:np.array(v,dtype=ty)for n,v,ty in zip(
        ("pitch","layout","recent","options","clock","target"),zip(*windows(f.panel,x,t)),
        (np.int16,np.int16,np.float32,np.float32,np.float64,np.float32))}
    h=pack(record,**d)
    put(file,dict(id=key,sha=h,url=f.url,row=j,first=f.first,initial=initial,
                  block=sha(buf),header=stamp(f.proof(root)),unit=j if f.panel=="Jump"else f.index))


def assemble(root,work):
    smoke,wave=prior_hashes(work)
    prior=work/"h53/reserve/panels"
    for n in ("Buoyant","Interface","Inclusion"):
        (smoke if n=="Buoyant" else wave).update(
            q["proof"]["initial"] for q in get(prior/(n+"Sources.json")))
    shear=set(get(work/"subspace_extra_raw/Shear.source.json")["splits"]["test"]["ranges"].values())
    panel=root/"panels"
    summary={}
    for name,want in zip(PANELS,(100,152,48,70)):
        rows=[]
        proof=[]
        for f,ids in inventory():
            if f.panel!=name:continue
            for j in ids:
                key=tag(f,j)
                q=get(root/"proof"/(key+".json"))
                path=root/"cache"/(key+".npz")
                assert q["sha"]==stamp(path) and q["id"]==key and q["header"]==stamp(f.proof(root))
                with np.load(path,allow_pickle=False)as z:r=dict(z)
                r["unit"]=np.full(len(r["clock"]),q["unit"],np.int16)
                r["record"]=np.full(len(r["clock"]),len(rows),np.int16)
                rows.append(r)
                proof.append(q)
        assert len(rows)==want
        d={k:np.concatenate([r[k] for r in rows]) for k in rows[0]}
        assert len(d["target"])==want*len(list(centers(name)))*6
        targets=pack(panel/(name+"Answer.npz"),target=d.pop("target"))
        options=pack(panel/(name+"Options.npz"),options=d.pop("options"))
        public=pack(panel/(name+"Public.npz"),**d)
        put(panel/(name+"Sources.json"),proof)
        history=dict(Jump=wave,Smoke=smoke,Shear=shear).get(name)
        key="block" if name=="Shear"else "initial"
        hashes=[r[key]for r in proof]
        summary[name]=dict(public=public,options=options,targets=targets,
                           sources=stamp(panel/(name+"Sources.json")),records=want,
                           windows=len(d["unit"]),units=len(np.unique(d["unit"])),
                           check=key,check_unique=len(set(hashes)),
                           distinct_blocks=len(set(q["block"]for q in proof)),
                           matched=None if history is None else sum(h in history for h in hashes))
    put(panel/"manifest.json",summary)
    for name,x in summary.items():
        print(name,{k:v for k,v in x.items()if len(str(v))<60})


def run(root,phase,workers=5):
    items=list(inventory())
    assert Counter(f.panel for f,ids in items for _ in ids)==dict(Jump=100,Smoke=152,Shear=48,Thermal=70)
    if phase=="assemble":return assemble(root,root.parent.parent)
    failed=[]
    with ThreadPoolExecutor(max_workers=workers)as pool:
        if phase=="header":tasks={pool.submit(header,root,f):(f.panel,f.index) for f,ids in items}
        elif phase=="pull":tasks={pool.submit(pull,root,f,i):tag(f,i) for f,ids in items for i in ids}
        else:raise ValueError(phase)
        for k,p in enumerate(as_completed(tasks)):
            try:p.result()
            except Exception as e:
                failed.append(tasks[p])
                print(tasks[p],type(e).__name__,str(e)[:100],flush=True)
            if not (k+1)%20:print("progress",k+1,len(tasks),flush=True)
    print(phase,"done",len(tasks)-len(failed),"fail",len(failed),flush=True)
    if failed:raise RuntimeError(failed[:10])


if __name__=="__main__":
    run(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3])if len(sys.argv)>3 else 5)
