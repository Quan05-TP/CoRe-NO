"""One non-overlapping pass over each bank slot.

Each row keeps the union of sensor coordinates plus the strip response.
Reader jobs can request one layout. They never see the other columns.
Only simulations with a private new seed can enter the evaluation split.
"""
from pathlib import Path
from hashlib import sha256
import json,sys,time,shutil
import numpy as np
from . import intake as I

# Slots within an index and all siblings always travel together.
SPLIT={"study":((0,224),(256,1440)),"design":((224,228),),
       "cal":((1440,1464),),"closed":((1464,1536),)}
WIDTH=32


def spans(group):
    for a,b in SPLIT[group]:
        for j in range(a,b,WIDTH):
            yield j,min(b,j+WIDTH)


def layout():
    sets=I.arrays()
    g=I.sites()
    ids=np.unique(np.concatenate(list(sets.values())))
    assert len(ids)==287
    cols=np.r_[ids,len(g)+np.arange(160)]
    mapping={name:np.r_[np.searchsorted(ids,v),len(ids)+np.arange(160)]
             for name,v in sets.items()}
    for k,w in mapping.items():
        assert np.array_equal(cols[w],np.r_[sets[k],len(g)+np.arange(160)])
    return g,cols,mapping


def locate(root,family,group,j,slot):
    if slot not in range(8) or family not in I.FAMILIES:
        raise ValueError("piece")
    return root/"selected"/group/family/f"shard{slot}_{j:04d}.npy"


def task(root,slot,groups=("design","cal","study")):
    g,cols,_=layout()
    if not slot in range(8):
        raise ValueError("slot")
    t=time.monotonic()
    free=shutil.disk_usage(root).free
    print("free",free,flush=True)
    if free<48*10**9:
        raise OSError("insufficient remaining volume for selected arrays")
    for group in groups:
        for j,end in spans(group):
            for family in I.FAMILIES:
                path=locate(root,family,group,j,slot)
                path.parent.mkdir(exist_ok=True,parents=True)
                record=path.with_suffix(".json")
                if path.exists() and record.exists():
                    old=json.loads(record.read_bytes())
                    if I.tag(np.load(path,mmap_mode="r",allow_pickle=False))!=old["digest"]:
                        raise ValueError(path)
                    continue
                h=sha256()
                ng=80 if family=="plume"else 128
                z=np.empty((end-j,ng,4,len(cols)),np.float32)
                for b in range(j,end):
                    u=I.piece(root/"bank",family,slot,b,g)
                    h.update(u.data)
                    z[b-j]=u[...,cols]
                    if not np.array_equal(z[b-j,:1],u[:1,...,cols]):
                        raise ArithmeticError("projection")
                z=z.reshape(-1,4,len(cols))
                temp=path.with_suffix(".pending.npy")
                np.save(temp,z,allow_pickle=False)
                a=I.tag(z)
                if I.tag(np.load(temp,mmap_mode="r",allow_pickle=False))!=a:
                    raise ArithmeticError("readback")
                row=dict(family=family,group=group,slot=slot,start=j,end=end,
                         digest=a,source=h.hexdigest(),columns=I.tag(cols),
                         count=len(z))
                tmp=record.with_suffix(".pending.json")
                tmp.write_bytes((json.dumps(row,sort_keys=True)+"\n").encode())
                temp.replace(path)
                tmp.replace(record)
                del z
            print("stored",group,slot,end,round(time.monotonic()-t,2),flush=True)
    print("complete",slot,groups,flush=True)

def batches(root,group,family,mode,verify=True):
    if group not in ("design","cal","study"):
        raise ValueError("training access")
    g,cols,mapping=layout()
    idx=mapping[mode]
    ng=80 if family=="plume"else 128
    for j,end in spans(group):
        for slot in range(8):
            f=locate(root,family,group,j,slot)
            q=json.loads(f.with_suffix(".json").read_bytes())
            expect=dict(family=family,group=group,slot=slot,start=j,end=end,
                        count=(end-j)*ng,columns=I.tag(cols))
            if not all(q.get(k)==v for k,v in expect.items()):
                raise ValueError(str(f))
            z=np.load(f,mmap_mode="r",allow_pickle=False)
            if z.shape!=(expect["count"],4,len(cols))or z.dtype!=np.float32:
                raise ValueError("column count")
            if verify and q["digest"]!=I.tag(z):
                raise ValueError("file checksum")
            yield np.ascontiguousarray(z[...,idx]),q


def draw(root,group,family,mode,device,verify=True):
    import torch
    ng=80 if family=="plume"else 128
    n=sum(b-a for a,b in spans(group))*8*ng
    result=torch.empty((n,4,235),dtype=torch.float32,device=device)
    tags=[]
    l=0
    for a,q in batches(root,group,family,mode,verify):
        result[l:l+len(a)].copy_(torch.from_numpy(a))
        l+=len(a)
        tags.append(q["digest"])
    if l!=n:
        raise ValueError("missing inputs")
    return result,sha256("".join(tags).encode()).hexdigest()


if __name__=="__main__":
    task(Path(sys.argv[1]),int(sys.argv[2]))
