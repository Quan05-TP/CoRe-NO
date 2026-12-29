"""New station-outage targets, separated by trajectory from earlier H53 tests."""
from pathlib import Path
from dataclasses import replace
from concurrent.futures import ThreadPoolExecutor,as_completed
import sys,itertools
import numpy as np
import torch
from .archive import get,put,stamp,sha,pack
from .geometry import CORE,PRIMARY
from .span_data import inventory,header,request,GRIDS,A
from .curate import files,inspect,header_path
from .catalogue import centers
from .overlap import prior_hashes
from .layer import Layer,start,parameters,REFINE,compare,TICKS
from .array_data import heat_windows

from .cut_plan import PANELS,SITES
CASES=tuple(itertools.product((28000,52000,80000,122000,164000,204000),(.85,1.6,2.4,3.35),range(2)))
COUNTS=(100,48,152,160,70)
UNITS=(100,24,19,16,35)
WINDOWS=(900,3456,760,4320,420)
assert not set(SITES)&set(CORE)


def sources():
    for f,ids in inventory():
        if f.panel=="Jump":
            yield "Wave",replace(f,index=15,url=A.url("discontinuous",15,"train")),range(100)
        if f.panel=="Smoke":yield "Plume",f,range(16,24)
        if f.panel=="Thermal":yield "Thermal",f,range(34,36)
    for f in files():
        if f.panel=="Euler":yield "Gas",f,range(24,40)


def path(root,f):
    return header_path(root,f)if f.panel=="Euler"else f.proof(root)


def metadata(root,name,f,ids):
    if name=="Gas":inspect(root,f)
    else:header(root,f)
    proof=get(path(root,f))
    assert proof["file"]==vars(f)
    assert len(proof["clock"])==f.samples


def arrays(windows):
    obs=[]
    y=[]
    times=[]
    scales=[]
    for x,t,p,c,step in windows:
        h,w=x.shape[1:]
        xy=np.array(c)[:,None]+np.array(SITES+CORE)*p
        if step:xy[...,0]%=h
        assert xy.min()>=0 and (xy<np.array([h,w])).all()
        v=x[-5:,xy[:,:,0],xy[:,:,1]].transpose(1,0,2)
        obs.append(v[:,:,:-16])
        y.append(v[:,-1,-16:]-v[:,-2,-16:])
        times.extend([t[-5:]]*len(c))
        scales.extend([p if not step else step]*len(c))
    return dict(x=np.concatenate(obs).astype("f"),t=np.asarray(times,dtype=np.float64),
                y=np.concatenate(y).astype("f"),scale=np.asarray(scales,dtype=np.int16))


def store(root,name,k,unit,rows,proof):
    out=root/"cache"/f"{name}{k}.npz"
    record=pack(out,**rows)
    put(root/"proof"/f"{name}{k}.json",
        dict(panel=name,unit=unit,id=k,proof=proof,record=record))


def fetch(root,name,f,j,first_plume=16,first_thermal=34):
    if name in ("Wave","Scatter"):u=k=j
    if name=="Gas":k=16*f.index+j-24;u=j
    if name=="Plume":k=8*f.index+j-first_plume;u=f.index
    if name=="Thermal":k=2*f.index+j-first_thermal;u=f.index
    out=root/"proof"/f"{name}{k}.json"
    if out.exists():
        z=get(out)
        assert z["proof"]["url"]==f.url and z["proof"]["row"]==j
        assert z["record"]==stamp(root/"cache"/f"{name}{k}.npz")
        return
    meta=get(path(root,f))
    assert meta["file"]==vars(f)
    offset=f.offset+j*f.samples*f.frame
    def part(s,n):
        try:return request(f.url,offset+s*f.frame,n*f.frame,f.total,tries=4)[0]
        except OSError:
            if n==1:raise
            a=n//2
            return part(s,a)+part(s+a,n-a)
    initial=sha(part(0,1))
    raw=part(f.first,7)
    t=np.asarray(meta["clock"][f.first:f.first+7],np.float64)
    shape=(512,512)if name=="Gas"else GRIDS[f.panel]
    x=np.frombuffer(raw,f.dtype).reshape(7,*shape)
    def views():
        for p in ((1,3,6)if name in ("Wave","Scatter","Gas") else (1,3)):
            if name=="Gas":c=centers("Euler",p)
            else:
                def axis(d):
                    return (d//4,d*3//4) if p*18<=d//4 else (d//2,)
                c=list(itertools.product(*map(axis,shape)))
            yield x,t,p,c,0
    store(root,name,k,u,arrays(views()),dict(url=f.url,row=j,first=f.first,initial=initial,
                                          block=sha(raw),clock=t.tolist(),header=stamp(path(root,f))))


def collect(root,mode,workers=6):
    items=list(sources())
    failed=[]
    with ThreadPoolExecutor(max_workers=workers)as pool:
        if mode=="header":
            jobs={pool.submit(metadata,root,n,f,ids):(n,f.index)for n,f,ids in items}
        else:
            assert mode=="public" and all(path(root,f).exists()for n,f,ids in items)
            jobs={pool.submit(fetch,root,n,f,j):(n,f.index,j)for n,f,ids in items for j in ids}
        for i,t in enumerate(as_completed(jobs)):
            try:t.result()
            except Exception as e:
                failed.append(jobs[t])
                print("failed",jobs[t],type(e).__name__,str(e)[:100],flush=True)
            if (i+1)%30==0:print("complete",i+1,len(jobs),flush=True)
    print(mode,"finished",len(jobs)-len(failed),len(failed),flush=True)
    if failed:raise RuntimeError(failed[:5])


class NewLayer(Layer):
    def __init__(self,n,cases,device,table=CASES,start_seed=7511931,stride=1951):
        super().__init__(n,cases,device)
        self.start_seed=start_seed
        self.stride=stride
        # Same grid and unknowns, with new coefficients and perturbations.
        def visc(ra,pr,*_):return np.array([np.sqrt(pr/ra),1/np.sqrt(pr*ra)])
        ratio=np.stack([visc(*table[k])/visc(*parameters(k))for k in cases])
        self.diff=self.diff*self.torch(ratio)[:,:,None,None]
        self.stiffness=(self.diff*self.mask).amax((1,2,3))*self.dt
        assert (self.stiffness<2.78).all()

    def initial(self):
        a=np.stack([start(self.n,self.start_seed+self.stride*i)for i in self.cases])
        return self.project(torch.fft.rfft2(self.torch(np.stack([np.zeros_like(a),a],1))))


@torch.no_grad()
def run_layer(n,cases,device,table=CASES,start_seed=7511931,stride=1951):
    sim=NewLayer(n,cases,device,table,start_seed,stride)
    state=sim.initial()
    history=[]
    for j in range(max(TICKS)+1):
        if j in TICKS:history.append(sim.diagnostics(state))
        if j<max(TICKS):
            for _ in range(10*n//96):state=sim.step(state)
    data,wall,tail=[torch.stack(y,1).cpu().numpy()for y in zip(*history)]
    for i,k in enumerate(cases):
        ra,pr,_=table[k]
        cfl=float(sim.peak[i]*sim.dt*n/2.)
        assert np.isfinite(data[i]).all() and wall[i].max()<1.e-9 and cfl<1.
        assert np.isfinite(tail[i]).all() and data[i].shape==(len(TICKS),96,49)
        yield data[i],dict(case=k,size=n,ra=ra,pr=pr,seed=start_seed+stride*k,
                           peak_cfl=cfl,max_boundary=float(wall[i].max()),max_tail=float(tail[i].max()),
                           diffusion=float(sim.stiffness[i]),digest=sha(data[i].tobytes()))


def thermal(root,device="cuda",**lattice):
    for i in range(0,48,12):
        if all((root/"proof"/f"Rolls{k}.json").exists()for k in range(i,i+12)):continue
        for z,m in run_layer(96,range(i,i+12),device,**lattice):
            k=m["case"]
            if k in REFINE:pack(root/f"coarse{k}.npz",u=z)
            features=arrays((x,np.arange(7)*dt,1,c,h) for x,dt,h,c in heat_windows(z))
            store(root,"Rolls",k,k//2,features,m)
        print("thermal",i+12,flush=True)
    if not all((root/f"refine{k}.json").exists()for k in REFINE):
        for z,m in run_layer(192,REFINE,device,**lattice):
            k=m["case"]
            with np.load(root/f"coarse{k}.npz",allow_pickle=False)as archive:x=archive["u"]
            put(root/f"refine{k}.json",dict(fine=m,check=compare(x,z)))
            print("refined",k,flush=True)


def previous(work):
    smoke,waves=prior_hashes(work)
    group=dict(Wave=waves,Plume=smoke,Gas=set(),Thermal=set())
    for study,items in (("reserve",(("Inclusion","Wave"),("Interface","Wave"),("Buoyant","Plume"),
                                    ("Euler","Gas"))),
                        ("time",(("Jump","Wave"),("Smoke","Plume"),("Thermal","Thermal"))),
                        ("array",(("Wave","Wave"),("Plume","Plume")))):
        for file,key in items:
            z=get(work/"h53"/study/"panels"/(file+"Sources.json"))
            group[key].update(q.get("proof",q)["initial"] for q in z)
    return group


def assemble(root,panels_list=PANELS,counts=COUNTS,unit_counts=UNITS,window_counts=WINDOWS,old=None,
             split=None):
    if old is None:old=previous(root.parent.parent)
    summary={}
    panels=root/"panels"
    for name,count,units,windows in zip(panels_list,counts,unit_counts,window_counts):
        rows=[]
        proof=[]
        for k in range(count):
            p=root/"cache"/f"{name}{k}.npz"
            z=get(root/"proof"/f"{name}{k}.json")
            assert stamp(p)==z["record"] and z["id"]==k and z["panel"]==name
            proof.append(z)
            with np.load(p,allow_pickle=False)as doc:d=dict(doc)
            d["record"]=np.full(len(d["x"]),k,dtype=np.int16)
            d["unit"]=np.full(len(d["x"]),z["unit"],dtype=np.int16)
            rows.append(d)
        d={k:np.concatenate([q[k]for q in rows])for k in rows[0]}
        assert len(set(d["unit"]))==units and d["x"].shape==(windows,5,len(SITES))
        assert (np.diff(d["t"],axis=1)>0).all()
        assert d["y"].shape==(windows,16)
        put(panels/(name+"Sources.json"),proof)
        targets=pack(panels/(name+"Answer.npz"),target=d.pop("y"))
        if split is not None:public,extra=split(panels,name,d)
        else:public,extra=pack(panels/(name+"Public.npz"),**d),{}
        row=dict(windows=windows,units=units,records=count,public=public,targets=targets,
                 sources=stamp(panels/(name+"Sources.json")),**extra)
        if name=="Rolls":
            assert len(set(y["proof"]["digest"]for y in proof))==count
            for metric in ("peak_cfl","max_boundary","max_tail","diffusion"):
                row[metric]=max(y["proof"][metric] for y in proof)
            for j in REFINE:
                changes=get(root/f"refine{j}.json")["check"]["increments"]
                row["refine"+str(j)]=max(s/max(t,1.e-30)for _,_,s,t in changes)
            row["matched"]=0
        else:
            records=[q["proof"] for q in proof]
            ids=[(q["url"],q["row"])for q in records]
            assert len(set(ids))==count
            hashes=[q["initial"]for q in records]
            row.update(matched=sum(k in old[name]for k in hashes),unique=len(set(hashes)),
                       compared=len(old[name]),blocks=len(set(q["block"]for q in records)))
        summary[name]=row
        print(name,{k:v for k,v in row.items()if not isinstance(v,str)},flush=True)
    put(panels/"manifest.json",summary)


if __name__=="__main__":
    root=Path(sys.argv[1])
    mode=sys.argv[2]
    if mode=="assemble":assemble(root)
    elif mode=="thermal":thermal(root)
    else:collect(root,mode)
