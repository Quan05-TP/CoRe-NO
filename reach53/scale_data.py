"""New scale cohorts. Expose only the restricted files to inference."""
import itertools, sys
from concurrent.futures import ThreadPoolExecutor,as_completed
from dataclasses import dataclass,replace
from pathlib import Path
import h5py
import numpy as np
from . import center_data as center
from .cut_data import assemble,thermal,fetch,arrays,store,previous
from .archive import get,stamp,sha,put
from .span_data import Header,A,request
from .scale_plan import PANELS,UNITS

CASES=tuple(itertools.product((34000,60000,84000,132000,180000,210000),
                              (.92,1.54,2.72,3.42),range(2)))
CONC=((1,3,2),(1,4,1),(11,2,1),(11,4,3),(13,2,1),(13,3,2),(15,1,1),(15,4,1),
      (15,5,2),(17,4,1),(3,2,1),(5,1,2),(5,4,1),(7,2,1),(7,3,2),(9,1,2))
PATTERNS=("bubbles_F_0.098_k_0.057","gliders_F_0.014_k_0.054","maze_F_0.029_k_0.057",
          "spirals_F_0.018_k_0.051","spots_F_0.03_k_0.062","worms_F_0.058_k_0.065")
N=sum(d for a,b,d in CONC)
COUNTS=(100,48,160,120,N)
WINDOWS=(900,3456,800,600,9*N)
ARCH="https://huggingface.co/datasets/polymathic-ai/"
GRAY=ARCH+"gray_scott_reaction_diffusion/resolve/913ef5679d5c4b4ccd6fcd52c055509dfbf190f9/"
ACTIVE=ARCH+"active_matter/resolve/dc3e9135a75b4e5a0d979086219fc97fe668f7a3/"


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
    side:int
    start:int

    @property
    def frame(self):return 4*self.side**2

    @property
    def outside(self):return self.offset+self.frame*self.rows*self.samples

    def proof(self,root):return root/"headers"/f"{self.panel}{self.index}.json"


def sources():
    for name,f,_ in center.sources():
        if name=="Plume":yield name,f,range(8,16)
        else:
            assert name=="Scatter"
            yield name,replace(f,index=34,url=A.url("inclusions",34,"valid")),range(100)
    for i,p in enumerate(PATTERNS):
        u=GRAY+"data/valid/gray_scott_reaction_diffusion_"+p+".hdf5"
        yield "Reaction",File("Reaction",i,u,"t0_fields/B",2650800128,1333788672,
                              20,1001,44,128,20*i),range(20)
    start=0
    for i,(z,a,n)in enumerate(CONC):
        u=ACTIVE+f"data/valid/active_matter_L_10.0_zeta_{z}.0_alpha_-{a}.0.hdf5"
        t=(276824064,511705088,738197504)[n-1]
        yield "Active",File("Active",i,u,"t0_fields/concentration",t,16777216,
                             n,81,34,256,start),range(n)
        start+=n


def header(root,name,f,ids):
    if not isinstance(f,File):return center.header(root,name,f,ids)
    path=f.proof(root)
    if path.exists():
        assert get(path)["file"]==vars(f)
        return
    r=Header(f)
    with h5py.File(r,"r")as data:
        v=data[f.key]
        assert v.shape==(f.rows,f.samples,f.side,f.side) and v.dtype.str=="<f4"
        assert v.id.get_offset()==f.offset and not v.chunks
        t=data["dimensions/time"][:]
        assert t.shape==(f.samples,)and np.all(np.diff(t)>0)
    put(path,dict(file=vars(f),clock=t.tolist(),head=sha(r.head),
                  ranges=[[s,n,sha(b)]for (s,n),b in sorted(r.blobs.items())]))


def grab(root,name,f,j):
    if not isinstance(f,File):return fetch(root,name,f,j,first_plume=8)
    k=f.start+j
    path=root/"proof"/f"{name}{k}.json"
    if path.exists():
        q=get(path)
        assert q["proof"]["url"]==f.url and q["proof"]["row"]==j
        assert q["record"]==stamp(root/"cache"/f"{name}{k}.npz")
        return
    src=f.proof(root)
    q=get(src)
    assert q["file"]==vars(f)
    off=f.offset+j*f.frame*f.samples
    def block(i,n):
        try:return request(f.url,off+i*f.frame,n*f.frame,f.total,tries=4)[0]
        except OSError:
            if n<=1:raise
            a=n//2
            return block(i,a)+block(i+a,n-a)
    initial=sha(block(0,1))
    raw=block(f.first,7)
    x=np.frombuffer(raw,"<f4").reshape(7,f.side,f.side)
    assert np.isfinite(x).all()
    clock=np.array(q["clock"])[f.first:f.first+7]
    def windows():
        for p in ((1,3,6)if f.side==256 else (1,3)):
            pts=(f.side//4,3*f.side//4)if 18*p<=f.side//4 else (f.side//2,)
            yield x,clock,p,list(itertools.product(pts,pts)),0
    store(root,name,k,f.index,arrays(windows()),dict(url=f.url,row=j,first=f.first,
          initial=initial,block=sha(raw),clock=clock.tolist(),header=stamp(src)))


def collect(root,mode,workers=5):
    failed=[]
    with ThreadPoolExecutor(workers)as pool:
        items=list(sources())
        if mode=="header":
            jobs={pool.submit(header,root,n,f,ids):(n,f.index)for n,f,ids in items}
        else:
            assert mode=="public"and all(f.proof(root).exists()for n,f,ids in items)
            jobs={pool.submit(grab,root,n,f,j):(n,f.index,j)for n,f,ids in items for j in ids}
        for i,q in enumerate(as_completed(jobs)):
            try:q.result()
            except Exception as exc:
                print("failed",jobs[q],type(exc).__name__,str(exc)[:85],flush=True)
                failed.append(jobs[q])
            if (i+1)%32==0:print("complete",i+1,len(jobs),flush=True)
    print(mode,"completed",len(jobs)-len(failed),len(failed),flush=True)
    if failed:raise ArithmeticError(failed[:4])


def join(root):
    old=previous(root.parent.parent)
    for study in ("cut","witness","fork","center"):
        for name in ("Wave","Scatter","Plume"):
            path=root.parent/study/"panels"/(name+"Sources.json")
            if path.exists():
                pool=old["Wave" if name!="Plume" else name]
                pool.update(z["proof"]["initial"]for z in get(path))
    old.update(Scatter=old["Wave"],Reaction=set(),Active=set())
    assemble(root,PANELS,COUNTS,UNITS,WINDOWS,old)


if __name__=="__main__":
    root=Path(sys.argv[1])
    mode=sys.argv[2]
    if mode=="thermal":thermal(root,table=CASES,start_seed=11790541,stride=1871)
    elif mode=="assemble":join(root)
    else:collect(root,mode)
