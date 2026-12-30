"""Cluster-only curation and independent lineage manifests."""
from pathlib import Path
import sys,torch,itertools
import numpy as np,h5py
from . import fetch76 as dl,solve76 as sim,layout74 as l
from .registry import ar,SLOTS,table,checked,save
from reach53.budget import configure

NAMES={"field":sim.NAMES,"external":("Arena","Elastic"),"replay":dl.SEEN}
ROOT="books76a"
UNITS={"Internal":144,"Exchange":144,"Arena":56,"Elastic":6,"Scatter":20,"Thermal":35}
SITES={"Arena":[(48,96)],"Elastic":list(itertools.product((128,256,384),repeat=2)),
       "Scatter":[(128,128)],"Thermal":[(128,64),(384,64)]}


def label(p,d,g):return f"{p}_d{d}_g{g}"


def plans(group):
    for p in NAMES[group]:
        for g in l.GAPS:yield p,1,g


def material(p,g):
    v,ix,iy=l.past(g)
    sensor=v.copy()
    if p=="Arena":
        sensor[:,0]-=14*np.where(v[:,0]>=0,1,-1)
        assert np.array_equal(sensor[ix]-sensor[iy[:,0,:1]][:,:,None,:],
                              v[ix]-v[iy[:,0,:1]][:,:,None,:])
        assert np.array_equal(sensor[iy]-sensor[iy[:,0,:1]][:,:,None,:],
                              v[iy]-v[iy[:,0,:1]][:,:,None,:])
    assert len(sensor)==len(set(map(tuple,sensor)))==4060
    assert np.max(np.abs(sensor[:,:2]+.5),-1).min()>=g+1.5
    return sensor


def frames(home,p,i,row):
    f=dl.file(home,p,i)
    assert ar.stamp(f)==row["sha"]
    if p in dl.SEEN:
        shape=(256,256)if p=="Scatter"else(512,128)
        yield np.fromfile(f,dtype="<f4").reshape(97,*shape)
    else:
        with h5py.File(f)as h:
            if p=="Arena":
                x=h["pres"]
                assert x.shape==(88,96,192)and np.all(np.diff(h["time"][:])>0.)
                yield x[:].astype("f")
            else:
                x=h["t0_fields/pressure"]
                assert x.shape[1:]==(60,512,512)
                for z in x:yield z.astype("f")


def loc(home,p,i,g,role):
    return home/ROOT/p/f"{p}_{i}_{g}_{role}.npz"


def extract(p,z,g):
    a,b=SITES[p][0]
    base=torch.as_tensor(z,device="cuda")
    start=32 if p in dl.SEEN else 28
    t=np.arange(start,len(z),8)
    offsets=np.stack((t*0,t*0,t),-1)
    h=material(p,g)
    vals=[]
    for i,j in SITES[p]:
        def samples(index):
            q=index+np.array([i,j,0])
            assert np.min(q)>=0 and (q<np.array((*z.shape[1:],len(z)))).all()
            x,y,u=torch.as_tensor(q,device=base.device).unbind(-1)
            return base[u,x,y]
        v=samples(l.array(g)[None]+offsets[:,None,None])
        y=samples(l.TARGET[None]+offsets[:,None]).double()
        vals.append(dict(history=samples(h),pilot=v[:,0,:27],extra=v[:,:,27:],answer=y[:,16:]-y[:,:16]))
    return {k:torch.stack([row[k]for row in vals]).cpu().numpy()for k in sim.ROLES}


def split(home,slot,key):
    configure()
    doc=checked(home/dl.ROOT/"inventory.json",key)
    rows=[]
    for p,i,meta in doc["entries"][slot::8]:
        codes={}
        batch=[]
        for z in frames(home,p,i,meta):
            assert np.isfinite(z).all()
            batch.append({g:extract(p,z,g)for g in l.GAPS})
        for g in l.GAPS:
            for role in sim.ROLES:
                x=np.concatenate([r[g][role]for r in batch])
                codes[str(g)+role]=save(loc(home,p,i,g,role),v=x)
        rows.append(dict(name=p,index=i,units=len(batch),sites=len(SITES[p]),shape=z.shape,
                  files=codes,origin=meta["origin"],start=meta["start"],source=meta["sha"]))
        print("complete",p,i,len(batch),z.shape,flush=True)
    ar.put(home/ROOT/(str(slot)+".json"),dict(rows=rows,key=key,slot=slot))
    print("end",slot,flush=True)


def collect(home,key):
    src=checked(home/dl.ROOT/"inventory.json",key)
    table0={}
    for slot in SLOTS:
        r=ar.get(home/ROOT/(str(slot)+".json"))
        assert (r["key"],r["slot"])==(key,slot)
        for row in r["rows"]:
            i,p=row["index"],row["name"]
            assert (p,i)not in table0
            for g in l.GAPS:
                for k in sim.ROLES:
                    assert ar.stamp(loc(home,p,i,g,k))==row["files"][str(g)+k]
            table0[p,i]=row
    assert set(table0)=={(p,i)for p,i,r in src["entries"]}
    for group in ("external","replay"):
        panel={}
        for name in NAMES[group]:
            data=[table0[k]for k in sorted(table0)if k[0]==name]
            assert sum(r["units"]for r in data)==UNITS[name]
            assert len({r["source"]for r in data})==len(data)
            panel[name]=data
        f=home/ROOT/(group+".json")
        ar.put(f,dict(key=key,records=panel,group=group,geometry=ar.stamp(Path(l.__file__))))
        print("inventory",group,ar.stamp(f),flush=True)


def inventory(home,group,key):
    if group=="field":return sim.inputs(home,1,key)["summary"]
    doc=checked(home/ROOT/(group+".json"),key)
    assert doc["group"]==group and doc["geometry"]==ar.stamp(Path(l.__file__))
    return doc["records"]


def data(home,group,raw,p,d,g,role):
    assert p in NAMES[group]and d==1 and role in sim.ROLES
    if group=="field":return sim.fetch(home,{"n":1,"summary":raw},p,g,role)
    return np.concatenate([ar.load(loc(home,p,z["index"],g,role),z["files"][str(g)+role])["v"]
        for z in raw[p]])


if __name__=="__main__":
    job,i,path,key=sys.argv[1:]
    if i=="collect":collect(Path(path),key)
    else:split(Path(path),int(i),key)
