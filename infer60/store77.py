"""Split verified public recordings on shared storage. No fit, no summary of outcomes."""
from pathlib import Path
import sys,re,torch,h5py,numpy as np
from . import fetch77 as dl,layout74 as l
from .registry import ar,checked,SLOTS,save
from reach53.budget import configure

ROOT="books77a"
NAMES={"field":("Vortex","Drop")}
UNITS={"Vortex":120,"Drop":20}
ROLES=("history","pilot","extra","answer")


def label(p,d,g):return f"{p}_d{d}_g{g}"


def plans(group):
    for p in NAMES[group]:
        for g in (14,4):yield p,1,g


def loc(home,p,i,g,r):return home/ROOT/str(i)/f"{p}_{g}_{r}.npz"


def sample(home,p,slot):
    path=dl.file(home,p)
    ids=list(range(slot,UNITS[p],8))
    if p=="Vortex":
        a=np.load(path,mmap_mode="r",allow_pickle=False)
        assert a.shape==(120,320,256,256)
        v=np.stack([a[i,:85,64:192,64:192]for i in ids])
        origins=[str(i)for i in ids]
    else:
        with h5py.File(path,"r")as f:
            keys=sorted(f,key=lambda p:int(p.split("_")[0]))
            assert len(keys)==UNITS[p]
            for i,name in enumerate(keys):
                assert name.startswith(f"{i:03d}_Mas{(1.05,3.35)[i//2%2]:.2f}_sd{i//4+1}_")
                assert f[name]["pressure"].shape==(101,1,256,256)
            assert len(set(keys))==len(keys)
            origins=[keys[i]for i in ids]
            v=np.stack([f[label]["pressure"][:85,0,64:192,64:192]for label in origins])
    assert v.shape==(len(ids),85,128,128)
    z=torch.as_tensor(v.astype("f",copy=False),device="cuda")
    records=[dict(record=p,index=i,sample=name,source=dl.RAW[p][-1])
             for i,name in zip(ids,origins)]
    return records,z


@torch.no_grad()
def run(home,i,key):
    configure()
    assert torch.cuda.device_count()==1 and "A800"in torch.cuda.get_device_name()
    assert checked(home/dl.ROOT/"manifest.json",key)["sources"]==dict(dl.sources())
    docs={}
    for p in NAMES["field"]:
        rows,z=sample(home,p,i)
        files={}
        for g in (14,4):
            v=l.read(z,g)
            assert v["pilot"].shape==(len(rows),8,27)and v["extra"].shape==(len(rows),8,3,48)
            for role,value in v.items():
                f=loc(home,p,i,g,role)
                files[f.stem]=save(f,v=value.cpu().numpy())
        docs[p]=dict(origins=rows,files=files)
        print("complete",p,i,len(rows),flush=True)
    ar.put(home/ROOT/str(i)/"proof.json",dict(key=key,docs=docs))
    print("end",i,flush=True)


def collect(home,key):
    checked(home/dl.ROOT/"manifest.json",key)
    out={}
    for p in NAMES["field"]:
        rows=[]
        files=[]
        for i in SLOTS:
            r=ar.get(home/ROOT/str(i)/"proof.json")
            assert r["key"]==key
            doc=r["docs"][p]
            assert [t["index"]for t in doc["origins"]]==list(range(i,UNITS[p],8))
            for g in (14,4):
                for role in ROLES:
                    f=loc(home,p,i,g,role)
                    assert ar.stamp(f)==doc["files"][f.stem]
            files.append(doc["files"])
            rows.extend(doc["origins"])
        rows.sort(key=lambda r:r["index"])
        assert len(set(row["sample"]for row in rows))==len(rows)==UNITS[p]
        out[p]=dict(origins=rows,files=files)
        for g in (14,4):
            h=data(home,"field",out,p,1,g,"history")
            x=data(home,"field",out,p,1,g,"pilot")
            z=np.concatenate((h,x.reshape(len(x),-1)),1)
            print("distinct exterior records",p,g,len(np.unique(z,axis=0)),len(z),flush=True)
    f=home/ROOT/"manifest.json"
    ar.put(f,dict(inputs=key,records=out))
    print("manifest",ar.stamp(f),flush=True)


def inventory(home,group,key):
    raw=checked(home/ROOT/"manifest.json",key)
    assert group=="field"
    checked(home/dl.ROOT/"manifest.json",raw["inputs"])
    return raw["records"]


def data(home,group,raw,p,d,g,role):
    assert group=="field"and p in NAMES[group]and d==1 and role in ROLES
    z=[]
    order=[]
    for i in SLOTS:
        f=loc(home,p,i,g,role)
        v=ar.load(f,raw[p]["files"][i][f.stem])["v"]
        ids=list(range(i,UNITS[p],8))
        assert len(v)==len(ids)
        z.append(v)
        order.extend(ids)
    return np.concatenate(z)[np.argsort(order)]


if __name__=="__main__":
    stage,slot,path,key=sys.argv[1:]
    if slot=="collect":collect(Path(path),key)
    else:run(Path(path),int(slot),key)
