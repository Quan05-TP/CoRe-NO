"""Build paired source rows. No access to prospective held-out arrays."""
from pathlib import Path
import sys,time
import torch,numpy as np
from reach53.budget import configure,clock,digest,purge
from . import evidence72 as e, sim72 as sim, book70 as b
from .book70 import ar,save,TICKS

BUILD="design72a"
BASE="SelfScale"


def models(home,i):
    files=b.replay.old.match68.verify(home,i,BASE)
    return {t:b.replay.old_model(home,i,BASE,t,"cuda")for t in TICKS},files["file"]


def learn(g,x,y,q,target,code,maps,model):
    out=[]
    for a in range(6):
        j=torch.as_tensor(np.flatnonzero(code==a),device=q.device)
        z,u=e.encode(g,a,x[j,:,a],y[j],q[j,None,a],maps[j],model)
        out.append(torch.cat((z[:,0],(target[j]/u[:,0]).float()),-1))
    data=torch.cat(out)
    assert data.isfinite().all() and data.shape==(len(x),e.INPUT+16)
    return data


def read(home,slot,tick):
    folder=home/BUILD/str(slot)
    d=ar.get(folder/"proof.json")
    assert d["slot"]==slot and d["base"]==b.replay.old.match68.verify(home,slot,BASE)["file"]
    batches=[]
    for label in d["parts"]:
        f=folder/(label+".npz")
        doc=b.checked(f.with_suffix(".json"),d["parts"][label])
        assert doc["id"]==label and doc["base"]==d["base"]
        batches.append(torch.as_tensor(ar.load(f,doc["sha"])[tick],device="cuda"))
    data=torch.cat(batches)
    assert data.shape==(sim.COUNT,e.INPUT+16)and data.isfinite().all()
    return data,dict(base=d["base"],proof=ar.stamp(folder/"proof.json"),
           key=digest(data),tick=tick,n=len(data))


def shape(g,h,q):
    ix=torch.as_tensor(sim.random.locations(g)[2],device=h.device)
    x,y=sim.data.gather(h,g)
    return x,y,q[:,ix]


@torch.no_grad()
def run(home,i):
    assert torch.cuda.device_count()==1 and "A800"in torch.cuda.get_device_name()
    begin=clock("cuda")
    anchors,base=models(home,i)
    folder=home/BUILD/str(i)
    folder.mkdir(exist_ok=True,parents=True)
    done={}
    parts=sim.groups(i)
    per=16
    assert len(parts)%per==0
    for start in range(0,len(parts),per):
        name=f"rows{start:04d}"
        f=folder/(name+".npz")
        stamp=f.with_suffix(".json")
        if not stamp.exists():
            batches={t:[]for t in TICKS}
            inputs=[]
            since=clock("cuda")
            for idx in range(start,start+per):
                token=parts[idx]
                h,q,target,a,rec=sim.sample(home,i,"learn",idx,token,"cuda")
                x,y,values=shape(token[-1],h,q)
                maps=sim.maps(h,token[-1])
                inputs.append(rec)
                for t in TICKS:
                    z=learn(token[-1],x,y,values,target,a,maps,anchors[t])
                    batches[t].append(z)
                if idx==0:print("first",i,z.shape,clock("cuda")-begin,flush=True)
            sha=save(f,**{k:torch.cat(v).cpu().numpy()for k,v in batches.items()})
            ar.put(stamp,dict(sha=sha,base=base,id=name,sources=inputs,
                         seconds=clock("cuda")-since,slot=i))
        d=ar.get(stamp)
        assert d["sha"]==ar.stamp(f) and d["id"]==name and d["base"]==base
        done[name]=ar.stamp(stamp)
        print("complete",i,name,round(d["seconds"],3),flush=True)
    ar.put(folder/"proof.json",dict(parts=done,base=base,slot=i))
    for tick in TICKS:
        _,doc=read(home,i,tick)
        print("verified",i,tick,doc["n"],doc["key"],flush=True)
    print("end",i,flush=True)


if __name__=="__main__":
    job,idx,path=sys.argv[1:]
    assert job==BUILD
    configure()
    run(Path(path),int(idx))
