"""Collect source proposals once per clock for budget-matched learners."""
import sys
from pathlib import Path
import torch,numpy as np
from reach53.budget import configure,clock
from . import sim72 as sim,build72 as src,routing73 as r
from .registry import ar,table,save,TICKS,SLOTS,checked

ROOT="experiments73a"
BLOCK=12


def source(g,h,q,y,mode,index,model):
    x,labels,packet=src.shape(g,h,q)
    h0,hist=r.prepare(g,x)
    # All decision contexts precede purchases. A field query only consumes
    # the packet of its chosen layout. Proposals for other layouts are
    # constructed solely in the paired decision *training* environment.
    if mode=="decide":
        pilot=packet[:,None,0,:27]
        plan=r.action(g,pilot,h0)
    paid=[]
    observation=[]
    for a in range(6):
        if mode=="learn":
            sl=torch.tensor(np.flatnonzero(index==a),device=h.device)
        else:sl=slice(None)
        xx=x[sl,:,a]
        label=labels[sl]
        old=r.records(g,a,xx,label,hist[sl],model)
        if mode=="decide":
            exposure=r.before(g,a,pilot,old,xx,label,*plan)
            observation.append(exposure[:,0])
        z,u=r.after(g,a,xx,label,packet[sl,None,a],h0[sl],old,model)
        target=y[sl].double()/u[:,0]
        if mode=="learn":
            paid.append(torch.cat((z[:,0],target.float()),-1))
        else:
            scale=r.e.pilot(pilot)[0][:,0]
            paid.append(torch.cat((z[:,0],target.float(),(u[:,0]/scale).float()),-1))
    if mode=="learn":
        data=torch.cat(paid)
        assert data.shape==(len(h),r.INPUT+16)
        return data
    x=torch.stack(observation,1)
    z=torch.stack(paid,1)
    out=torch.cat((x,z),-1)
    assert out.shape==(len(h),6,r.QINPUT+r.INPUT+17)
    return out


def file(home,i,mode):
    assert mode in sim.MODES and i in SLOTS
    return home/ROOT/str(i)/mode


def load(home,i,t,mode,device="cuda"):
    root=file(home,i,mode)
    doc=ar.get(root/"proof.json")
    assert doc["mode"]==mode and doc["slot"]==i
    assert doc["base"]==src.b.replay.old.match68.verify(home,i,src.BASE)["file"]
    for label,key in doc["parts"].items():
        meta=checked(root/(label+".json"),key)
        assert meta["base"]==doc["base"]and meta["id"]==label
        a=ar.load(root/(label+".npz"),meta["sha"])[t]
        yield torch.as_tensor(a,device=device)


def job(home,i,mode,anchors,base):
    folder=file(home,i,mode)
    done={}
    assert len(sim.groups(i))%BLOCK==0
    for start in range(0,len(sim.groups(i)),BLOCK):
        label=f"rows{start:04d}"
        f=folder/(label+".npz")
        rec=f.with_suffix(".json")
        if not rec.exists():
            begin=clock("cuda")
            batches={t:[]for t in TICKS}
            logs=[]
            for j in range(start,start+BLOCK):
                token=sim.groups(i)[j]
                h,q,y,a,check=sim.sample(home,i,mode,j,token,"cuda")
                logs.append(check)
                for t in TICKS:
                    z=source(token[-1],h,q,y,mode,a,anchors[t])
                    batches[t].append(z)
                if j==0:print("first",i,mode,z.shape,clock("cuda")-begin,flush=True)
            data={t:torch.cat(xs).cpu().numpy()for t,xs in batches.items()}
            sha=save(f,**data)
            ar.put(rec,dict(slot=i,mode=mode,id=label,base=base,sources=logs,sha=sha,
                   seconds=clock("cuda")-begin))
        d=ar.get(rec)
        assert (d["slot"],d["mode"],d["id"],d["base"],d["sha"])==(i,mode,label,base,ar.stamp(f))
        done[label]=ar.stamp(rec)
        print("complete",i,mode,label,round(d["seconds"],2),flush=True)
    ar.put(folder/"proof.json",dict(slot=i,mode=mode,parts=done,base=base))


@torch.no_grad()
def run(home,i):
    configure()
    assert torch.cuda.device_count()==1 and "A800"in torch.cuda.get_device_name()
    anchors,h=src.models(home,i)
    for mode in sim.MODES:
        job(home,i,mode,anchors,h)
    print("end",i,flush=True)


if __name__=="__main__":
    task,index,path=sys.argv[1:]
    assert task==ROOT
    run(Path(path),int(index))
