"""Separate numerical, development and within-instrument records for H74."""
from pathlib import Path
import sys
from itertools import product
import numpy as np,torch
from . import layout74 as l,solve74 as num,measure73 as m,score73 as s
from .inspect73 import KEYS,samples
from .registry import ar,checked,save,table,SLOTS,TICKS
from reach53.budget import configure
from .holdout70 import ROLES

ROOT="panels74"
DEV=("Guided","Foil10umcase06")
SIM=num.NAMES
FOIL=("Foil5umcase04","Foil5umcase07","Foil5umcase10")
NAMES={"field":SIM,"dev":DEV,"foil":FOIL}


def strides(name):
    if name in SIM:return (1,)
    return (1,4 if name=="Guided"else 16)


def plans(group):
    for p in NAMES[group]:
        for step in strides(p):
            for g in l.GAPS:yield p,step,g


def label(p,d,g):return f"{p}_{d}_{g}"


def folder(home,group):return home/ROOT/group


def file(base,i,p,d,g,role):
    assert role in ROLES
    return base/str(i)/(label(p,d,g)+"_"+role+".npz")


def roles(z,g):
    q=l.read(z,g)
    # The three additional diagnostics have a fixed price and are not
    # among the paid options offered to any of the deployed methods.
    from .axis73 import arrays
    blocks=[]
    for control in ("Far","Shift","Lag"):
        i,j,k=torch.as_tensor(arrays(g,0,control),device=z.device).T
        t=torch.arange(28,z.size(1),8,device=z.device)
        blocks.append(z[:,t[:,None]+k,i+64,j+64])
    extra=q["extra"]
    q["extra"]=torch.cat((extra,torch.stack(blocks,2)),2)
    return q


def check(home,group,i,name,z,proof,quarter):
    rec,meta,_=s.packs(home,"Guided"if name=="Guided"else "10um" if name in DEV else "5um",proof)
    root=folder(home,group)
    item={}
    for d in strides(name):
        for g in l.GAPS:
            r=rec[m.tag(name,d,g)]
            take=[j for j,w in enumerate(r["locations"])if w[0]==quarter]
            assert len(take)==9
            t=z[:,::d]
            blocks=roles(t,g)
            actual=m.get(home,rec,name,d,g,"answer")[take]
            np.testing.assert_array_equal(blocks["answer"].cpu().numpy(),actual)
            np.testing.assert_array_equal(blocks["pilot"].cpu().numpy(),m.get(home,rec,name,d,g,"pilot")[take])
            key=label(name,d,g)
            item[key]={k:save(file(root,i,name,d,g,k),v=blocks[k].cpu().numpy())for k in ROLES}
    return item


def build(home,group,i,proof=None):
    configure()
    root=folder(home,group)
    info={}
    if group=="dev":
        assert proof is None
        src,z=samples(home,i)
        name=DEV[i//4]
        k=i%4
        info[name+str(k)]=check(home,group,i,name,z,KEYS[src],k)
    else:
        assert group=="foil" and proof is not None
        # Forecast commitment of the **original** geometry first.
        book,_,_=s.packs(home,"5um",proof)
        assert sorted(set(x["name"]for x in book.values()))==list(FOIL)
        for idx in range(i,12,8):
            name=FOIL[idx//4]
            k=idx%4
            r=book[m.tag(name,1,14)]
            n=r["shape"][0]//4
            frames=[]
            for j,key in enumerate(r["hashes"]):
                f=home/"foil73a"/"5um"/f"Thot_{name[-2:]}_{j+1:02d}.mat"
                lo=max(0,n*k-j*4000)
                hi=min(4000,n*(k+1)-j*4000)
                if lo>=hi:continue
                assert ar.stamp(f)==key
                # Reuse the official fixed crop. Fields are retained on
                # the cluster only, and only exterior packets reach readers.
                part=m.read(f,"5um")[lo:hi]
                vals=np.stack([part[:,u-64:u+64,w-64:w+64]for u,w in m.centers(*part.shape[1:])])
                frames.append(vals)
                del part
            z=torch.as_tensor(np.concatenate(frames,1),device="cuda")
            assert z.shape==(9,n,128,128)
            info[name+str(k)]=check(home,group,i,name,z,proof,k)
            print("complete",i,name,k,flush=True)
    ar.put(root/str(i)/"proof.json",dict(info=info,forecast=proof,group=group,slot=i))
    print("end",i,flush=True)


def collect(home,group,key):
    assert group in {"dev","foil"}
    root=folder(home,group)
    records={}
    for i in SLOTS:
        doc=ar.get(root/str(i)/"proof.json")
        assert (doc["group"],doc["forecast"],doc["slot"])==(group,key,i)
        for label0,contents in doc["info"].items():
            assert label0 not in records
            records[label0]=dict(source=i,files=contents)
    for p,d,g in plans(group):
        for j in range(4):
            v=records[p+str(j)]
            for role in ROLES:
                assert ar.stamp(file(root,v["source"],p,d,g,role))==v["files"][label(p,d,g)][role]
    doc=root/"inventory.json"
    ar.put(doc,dict(records=records,group=group,proof=key,geometry=ar.stamp(Path(l.__file__))))
    print("inventory",group,ar.stamp(doc),flush=True)


def inventory(home,group,key):
    if group=="field":
        data=num.inputs(home,24,key)
        assert all(data[p]["passed"]for p in SIM)
        return data
    d=checked(folder(home,group)/"inventory.json",key)
    assert d["group"]==group and d["geometry"]==ar.stamp(Path(l.__file__))
    return d["records"]


def data(home,group,doc,name,d,g,role):
    assert (name,d,g)in plans(group)
    if group=="field":a=num.values(home,doc,name,g,role)
    else:
        blocks=[]
        for q in range(4):
            v=doc[name+str(q)]
            key=v["files"][label(name,d,g)][role]
            f=file(folder(home,group),v["source"],name,d,g,role)
            blocks.append(ar.load(f,key)["v"])
        a=np.concatenate(blocks)
    assert a.dtype==np.dtype("d"if role=="answer"else "f")and np.isfinite(a).all()
    return a


if __name__=="__main__":
    job,i,path,group,*keys=sys.argv[1:]
    key=keys[0]if keys else None
    if i=="collect":collect(Path(path),group,key)
    else:build(Path(path),group,int(i),key)
