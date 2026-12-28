"""Collect held treatments after the acquisition protocol was fixed."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
import sys,itertools
import numpy as np
import torch
from .archive import sha,stamp,get,put,pack
from .span_data import File,header,SMOKE,request,A,S
from .array_plan import GAPS,CORE,mesh,concatenate,K,public
from .layer import Layer,start,parameters,REFINE,compare,TICKS,ENDS,SCALES
from .overlap import prior_hashes

PANELS=("Wave","Rolls","Plume")
CASES=tuple(itertools.product((30000,56000,85000,130000,176000,212000),(.9,1.25,2.6,3.2),range(2)))


class NewLayer(Layer):
    def __init__(self,n,cases,device):
        super().__init__(n,cases,device)
        # Same grid and unknowns, with new coefficients and perturbations.
        def visc(ra,pr,*_):return np.array([np.sqrt(pr/ra),1/np.sqrt(pr*ra)])
        ratio=np.stack([visc(*CASES[k])/visc(*parameters(k))for k in cases])
        self.diff=self.diff*self.torch(ratio)[:,:,None,None]
        self.stiffness=(self.diff*self.mask).amax((1,2,3))*self.dt
        assert (self.stiffness<2.78).all()

    def initial(self):
        a=np.stack([start(self.n,6391931+1931*i)for i in self.cases])
        return self.project(torch.fft.rfft2(self.torch(np.stack([np.zeros_like(a),a],1))))


@torch.no_grad()
def run_layer(n,cases,device):
    sim=NewLayer(n,cases,device)
    state=sim.initial()
    history=[]
    for j in range(max(TICKS)+1):
        if j in TICKS:history.append(sim.diagnostics(state))
        if j<max(TICKS):
            for _ in range(10*n//96):state=sim.step(state)
    data,wall,tail=[torch.stack(y,1).cpu().numpy()for y in zip(*history)]
    for i,k in enumerate(cases):
        ra,pr,_=CASES[k]
        cfl=float(sim.peak[i]*sim.dt*n/2.)
        assert np.isfinite(data[i]).all() and wall[i].max()<1.e-9 and cfl<1.
        assert np.isfinite(tail[i]).all() and data[i].shape==(len(TICKS),96,49)
        yield data[i],dict(case=k,size=n,ra=ra,pr=pr,seed=6391931+1931*k,
                           peak_cfl=cfl,max_boundary=float(wall[i].max()),max_tail=float(tail[i].max()),
                           diffusion=float(sim.stiffness[i]),digest=sha(data[i].tobytes()))


def heat_windows(a):
    for h in SCALES:
        for end in ENDS:
            path=[TICKS.index(end+i*h) for i in range(-6,1)]
            yield a[path],h*.05,h,[(x,z)for x in (12,36,60,84)for z in (20,28)]


def arrange(name,windows):
    vals=[]
    scales=[]
    for x,dt,pitch,centers in windows:
        h,w=x.shape[1:]
        p=pitch if name!="Rolls" else 1
        for g in GAPS:
            xy=np.array(mesh()[0][GAPS.index(g)]+list(CORE))
            coords=np.array(centers)[:,None,:]+xy*p
            if name=="Rolls":coords[...,0]%=h
            assert coords.min()>=0 and (coords<np.array([h,w])).all()
            values=x[:,coords[:,:,0],coords[:,:,1]].transpose(1,0,2)
            target=values[:,-1,-16:]-values[:,-2,-16:]
            x0=torch.tensor(values[:,:,:-16],dtype=torch.float32)
            y=torch.tensor(target,dtype=torch.float32)
            z=concatenate(x0,y,torch.full((len(y),1),dt,dtype=torch.float32),g,0,False)
            vals.append(z.numpy())
            scales.extend([pitch]*len(y))
    return np.concatenate(vals),np.asarray(scales,dtype=np.int16)


def save(root,name,k,unit,features,proof):
    data,scale=features
    p=root/"cache"/f"{name}{k}.npz"
    h=pack(p,data=data,scale=scale)
    put(root/"proof"/f"{name}{k}.json",dict(panel=name,unit=unit,id=k,proof=proof,record=h))


def thermal(root,device="cuda"):
    for i in range(0,48,12):
        if all((root/"proof"/f"Rolls{k}.json").exists()for k in range(i,i+12)):continue
        for z,m in run_layer(96,range(i,i+12),device):
            k=m["case"]
            if k in REFINE:pack(root/f"coarse{k}.npz",u=z)
            save(root,"Rolls",k,k//2,arrange("Rolls",heat_windows(z)),m)
        print("thermal",i+12,flush=True)
    if not all((root/f"refine{k}.json").exists()for k in REFINE):
        for z,m in run_layer(192,REFINE,device):
            k=m["case"]
            with np.load(root/f"coarse{k}.npz",allow_pickle=False)as archive:x=archive["u"]
            put(root/f"refine{k}.json",dict(fine=m,check=compare(x,z)))
            print("refined",k,flush=True)


def files():
    yield File("Jump",14,A.url("discontinuous",14,"train"),
               "t0_fields/pressure",8111783936,50331648,100,102,44),list(range(100))
    for i,k in enumerate(SMOKE):
        yield File("Smoke",i,S.BASE+"NavierStokes2D_valid_"+k+".h5",
                   "valid/u",704729352,5384,32,56,25,"<f8"),list(range(8,16))


def fetch(root,f,j):
    wave=f.panel=="Jump"
    name="Wave" if wave else "Plume"
    k=j if wave else 8*f.index+j-8
    dest=root/"proof"/f"{name}{k}.json"
    if dest.exists():
        assert stamp(root/"cache"/f"{name}{k}.npz")==get(dest)["record"]
        return
    meta=get(f.proof(root))
    assert meta["file"]==vars(f)
    start=f.offset+j*f.samples*f.frame
    initial=sha(request(f.url,start,f.frame,f.total)[0])
    def block(first,count):
        try:return request(f.url,start+first*f.frame,count*f.frame,f.total,tries=3)[0]
        except OSError:
            if count==1:raise
            p=count//2
            return block(first,p)+block(first+p,count-p)
    raw=block(f.first,7)
    clock=np.asarray(meta["clock"][f.first:f.first+7],np.float64)
    dt=float(np.diff(clock).mean())
    assert np.allclose(np.diff(clock),dt,rtol=2.e-5)
    h=256 if wave else 128
    x=np.frombuffer(raw,f.dtype).reshape(7,h,h)
    def views():
        for p in ((1,3,6) if wave else (1,3)):
            cs=[h//4,3*h//4]if 19*p<=h//4 else [h//2]
            yield x,dt,p,list(itertools.product(cs,cs))
    save(root,name,k,j if wave else f.index,arrange(name,views()),
         dict(url=f.url,row=j,initial=initial,block=sha(raw),first=f.first,
              clock=clock.tolist(),header=stamp(f.proof(root))))


def collect(root,workers=6):
    failed=[]
    with ThreadPoolExecutor(max_workers=workers)as pool:
        list(pool.map(lambda item:header(root,item[0]),files()))
        jobs={pool.submit(fetch,root,f,j):(f.panel,f.index,j)for f,ids in files()for j in ids}
        for i,t in enumerate(as_completed(jobs)):
            try:t.result()
            except Exception as e:
                failed.append(jobs[t])
                print("failed",jobs[t],type(e).__name__,str(e)[:100],flush=True)
            if (i+1)%25==0:print("collected",i+1,flush=True)
    if failed:raise RuntimeError(failed[:5])
    print("complete",len(jobs))


def assemble(root):
    work=root.parent.parent
    smoke,waves=prior_hashes(work)
    for name in ("Inclusion","Interface","Buoyant"):
        group=smoke if name=="Buoyant" else waves
        group.update(z["proof"]["initial"] for z in get(work/"h53/reserve/panels"/(name+"Sources.json")))
    for name,group in (("Smoke",smoke),("Jump",waves)):
        group.update(z["initial"] for z in get(work/"h53/time/panels"/(name+"Sources.json")))
    summary={}
    panels=root/"panels"
    for name,records,n,windows in zip(PANELS,(100,48,152),(100,24,19),(2700,10368,2280)):
        rows=[]
        units=[]
        group=[]
        scales=[]
        proof=[]
        for k in range(records):
            p=root/"cache"/f"{name}{k}.npz"
            z=get(root/"proof"/f"{name}{k}.json")
            assert stamp(p)==z["record"] and z["id"]==k and z["panel"]==name
            proof.append(z)
            with np.load(p,allow_pickle=False)as doc:
                rows.append(doc["data"])
                scales.append(doc["scale"])
            units.extend([z["unit"]]*len(rows[-1]))
            group.extend([k]*len(rows[-1]))
        pool=np.concatenate(rows)
        scale=np.concatenate(scales)
        assert pool.shape==(windows,66+27*K) and len(set(units))==n
        a=pack(panels/(name+"Public.npz"),public=pool[:,:50],unit=np.asarray(units,dtype=np.int16),
               record=np.asarray(group,dtype=np.int16),scale=scale)
        b=pack(panels/(name+"Options.npz"),options=pool[:,50:-16].reshape(len(pool),K,27))
        c=pack(panels/(name+"Answer.npz"),target=pool[:,-16:])
        put(panels/(name+"Sources.json"),proof)
        summary[name]=dict(records=records,units=n,windows=windows,public=a,options=b,targets=c,
                           sources=stamp(panels/(name+"Sources.json")))
        row=summary[name]
        if name=="Rolls":
            assert len(set(z["proof"]["digest"]for z in proof))==48
            for metric in ("peak_cfl","max_boundary","max_tail","diffusion"):
                row[metric]=max(z["proof"][metric] for z in proof)
            for i in REFINE:
                check=get(root/f"refine{i}.json")["check"]["increments"]
                row["refine"+str(i)]=max(s/max(t,1.e-30) for _,_,s,t in check)
        else:
            previous=smoke if name=="Plume" else waves
            hashes=[z["proof"]["initial"] for z in proof]
            row.update(unique=len(set(hashes)),matched=sum(k in previous for k in hashes))
        print(name,{k:v for k,v in row.items() if not isinstance(v,str)},flush=True)
    put(panels/"manifest.json",summary)


if __name__=="__main__":
    folder=Path(sys.argv[1])
    if sys.argv[2]=="thermal":thermal(folder)
    if sys.argv[2]=="public":collect(folder)
    if sys.argv[2]=="assemble":assemble(folder)
