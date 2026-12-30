"""Replay the complete H69 comparison book under a locked H70 purchase."""
from pathlib import Path
import sys,time
import torch
import numpy as np
from reach53.budget import configure
from reach53.horizon_forecast import references
from . import support70 as sup,book70 as b,forecast69 as f,response69 as read
from .book70 import past as h,replay as r,ar,REFERENCE,EXTRA_PLANS,STEPS,COUNTS,design
from .ledger69 import ORIGINAL_LINEAR,LINEAR,TRAINED,MODEL,PRIMARY


def refpath(home,p,g,a):
    return home/REFERENCE/(b.name(p,g)+"_"+str(a)+".npz")


def reference(home,slot,key):
    """Untrained analytic controls run exactly once per layout."""
    configure()
    b.registered(home,key,b.PURCHASE)
    inv=b.identities(home)
    tasks=sorted([(p,g,a)for p,g in EXTRA_PLANS for a in range(6)],key=lambda v:-COUNTS[v[0]])
    bins=[[]for _ in b.SLOTS]
    weights=np.zeros(8)
    for p,g,a in tasks:
        j=weights.argmin()
        bins[j].append((p,g,a))
        weights[j]+=COUNTS[p]
    for p,g,a in bins[slot]:
        path=refpath(home,p,g,a)
        doc=path.with_suffix(".json")
        if not doc.exists():
            begin=time.monotonic()
            pil=b.arrays(home,inv,p,g,"pilot")
            add=b.arrays(home,inv,p,g,"extra")[:,:,a]
            v,scale=r.units(np.concatenate((pil,add),-1).reshape(-1,75))
            values=references(v,design(g)[a])
            assert tuple(values)==ORIGINAL_LINEAR
            field=np.stack(list(values.values()),1).astype("f")*scale[:,None]
            assert np.isfinite(field).all()and field.shape==(COUNTS[p],len(LINEAR),16)
            sha=b.save(path,field=field)
            ar.put(doc,dict(parent=key,sha=sha,panel=p,gap=g,layout=a,seconds=time.monotonic()-begin))
        info=ar.get(doc)
        assert key==info["parent"]and ar.stamp(path)==info["sha"]
        print("complete",slot,p,g,a,flush=True)
    print("end",slot,flush=True)


def control(home,p,g,a,key):
    path=refpath(home,p,g,a)
    doc=path.with_suffix(".json")
    start=time.monotonic()
    while not doc.exists():
        if time.monotonic()-start>1200:raise TimeoutError((p,g,a))
        time.sleep(1.)
    record=ar.get(doc)
    assert (record["parent"],record["panel"],record["gap"],record["layout"])==(key,p,g,a)
    return record


def prepare(home,slot,tick,weights,device):
    nets,heads=read.restore(home,slot,tick,weights["current"],device)
    earlier={k:r.old_model(home,slot,k,tick,device)for k in TRAINED}
    return nets,heads,earlier


def controls(g,device):
    return [f.states(g,j,device)for j in range(6)],f.Continue(g,device)


@torch.no_grad()
def previous(home,key,p,g,x,y,values,studies,state,subset=None):
    """Each branch is a separate policy intervention on the same row."""
    support=sup.check(home,p,g)
    if subset is not None:support={k:v[subset]for k,v in support.items()}
    def observe(a):
        doc=control(home,p,g,a,key)
        m=ar.load(refpath(home,p,g,a),doc["sha"])["field"]
        if subset is not None:m=m.reshape(-1,STEPS[p],len(LINEAR),16)[subset].reshape(-1,len(LINEAR),16)
        return m
    return evaluate(g,x,y,values,studies,state,support,observe)


@torch.no_grad()
def evaluate(g,x,y,values,studies,state,sources,observe):
    """Reuse the identical learned and analytic comparators on another archive."""
    support=dict(sources)
    nets,heads,archive=studies
    h69,_=read.predict(g,x,y,values,nets,heads,measure=False,packer=r.packet)
    z,u=zip(*(r.packet(values[:,:,a].contiguous(),g,a)for a in range(6)))
    packets=torch.stack(z,2).flatten(0,1)
    scale=torch.stack(u,2).flatten(0,1).double()
    fields={}
    for k,net in archive.items():
        if callable(getattr(net,"geometry",None)):net.geometry(g,None)
        out=f.runnet(net,packets)
        if k in h.ext.ANCHORS:
            support[k]=sup.raw(net,g,x).cpu().numpy()
        fields[k]=(out*scale).cpu().numpy()
        if k=="Gradient":
            derivatives,_,_=f.corrections(packets,out,*state)
            fields.update({n:d*scale.cpu().numpy()for n,d in derivatives.items()})
    assert set(support)==set(h.ext.ANCHORS)and PRIMARY in support
    ref=[observe(a)for a in range(6)]
    for k,v in zip(LINEAR,np.stack(ref,1).transpose(2,0,1,3)):fields[k]=v
    assert set(fields)==set(MODEL)
    v=values.cpu().numpy()
    t=values.shape[1]
    adapted=[]
    tx,ty=x.cpu().numpy(),y.cpu().numpy()
    for a,plan in enumerate(design(g)):
        anchor={k:support[k][:,:,a]for k in h.ext.ANCHORS}
        current={k:fields[k][:,a].reshape(-1,t,16)for k in h.ext.ANCHORS}
        updated,_,_=f.rollout(plan,tx[:,:,a],ty,v[:,:,a],anchor,current,device=x.device)
        adapted.append(updated.reshape(-1,len(h.ext.METHODS),16))
    adapted=np.stack(adapted,1)
    static=np.stack([fields[k]for k in MODEL],2)
    result=np.concatenate((h69["field"],adapted,static),2)
    np.testing.assert_allclose(result[:,:,h.READERS.index("OldNoHistory")],
              fields[PRIMARY],rtol=1.e-7,atol=1.e-13)
    assert result.shape==(len(packets),6,len(h.READERS),16)and np.isfinite(result).all()
    return result


if __name__=="__main__":
    task,i,root,key=sys.argv[1:]
    assert task==REFERENCE
    reference(Path(root),int(i),key)
