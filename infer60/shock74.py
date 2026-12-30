"""Paired response under a readout shock. Exploratory after the H74 scores."""
import sys
from pathlib import Path
from collections import defaultdict
import numpy as np,torch
from . import score74 as s,layout74 as l,compare74 as c,store74 as db
from .registry import ar,table,TICKS,SLOTS
from .report69 import archive
from reach53.budget import configure

KEY="be96c6086a6974293e863992439f41f5c11f1df5d786f390334d1ce84e291f68"
ROOT="shock74a"
SEED=74238953
PAIRS=(("Signed","Value"),("Shared","Direction"),("Shared","Along0"),("Shared","Along1"),
       ("H53","Dense"),("H53","Value"),("NoHistory","Value"),("Zero","Value"))
ctr=c.h.ctr
rms=c.h.rms


def inject(g,history,paid,y,noise,axis,amp):
    # Noise is sampled per physical address, not per layout.
    device=y.device
    def adjust(address,ends=None):
        a=torch.as_tensor(address,device=device,dtype=torch.long)
        k=a[...,2]
        if ends is not None:
            k=k+ends.reshape((-1,)+(1,)*k.ndim)
        assert k.min()>=0 and k.max()<85
        return noise[:,k,a[...,axis]+64]
    scale=rms(ctr(l.gather(history,g)[1])).square().mean(1).sqrt()*amp
    h=history.double()+scale[:,None]*adjust(l.past(g)[0])
    t=torch.arange(28,85,8,device=device)
    q=paid.double()+scale[:,None,None,None]*adjust(l.array(g),t)
    a=adjust(l.TARGET,t)
    change=scale[:,None,None]*(a[...,16:]-a[...,:16])
    assert (q[:,:,:,:27]==q[:,:,:1,:27]).all()
    torch.testing.assert_close(ctr(change),c.h.project(ctr(change),axis+1))
    return h.float(),q.float(),y+change


def predict(h,q,g,r,m):
    free=q[:,:,0,:27]
    act,_,_=c.buy(g,h,free,m)
    fixed=torch.arange(3,device=h.device)
    def ids(k):
        if k in l.LAYOUTS:return fixed[l.LAYOUTS.index(k)].expand(*free.shape[:2])
        return act[:,:,c.ACTIONS.index(k)].long()
    labels=("Signed","Shared","H53","NoHistory")
    use=[c.READERS.index(k)for k in labels]
    fields=torch.stack([c.read(g,j,h,q[:,:,j],r)[0][:,:,use]for j in range(3)],2)
    n,t=q.shape[:2]
    i=torch.arange(n,device=h.device)[:,None]
    w=torch.arange(t,device=h.device)
    for k,a in PAIRS:
        buy=ids(a)
        pred=torch.zeros_like(q[:,:,0,:16]).double()if k=="Zero"else fields[i,w,buy,labels.index(k)]
        yield k,a,ctr(pred),buy


def compare(p,u,v,axis):
    f=ctr(u)
    b=ctr(v)
    def strip(x):return x-c.h.project(x,axis+1)
    def total(x):return float(rms(x).sum())
    torch.testing.assert_close(strip(f),strip(b),atol=2.e-14,rtol=1.e-10)
    den=total(f)
    den2=total(b)
    lower=total(f-b)/(den+den2)
    clean=total(p-f)/den
    raw=total(p-b)/den2
    assert max(clean,raw)+2.e-13>=lower
    assert clean*den+raw*den2+2.e-12>=total(f-b)
    return dict(physical=clean,instrument=raw,unshared=total(strip(p-f))/total(strip(f)),
                physical_den=den,recorded_den=den2,bound=lower)


@torch.no_grad()
def run(home,i):
    configure()
    assert torch.cuda.device_count()==1 and "A800"in torch.cuda.get_device_name()
    book,purchases,readout=s.card(home,"field",KEY)
    assert readout["runs"][i]["weights"]==c.weights(home,i)[0]
    rows=[]
    for name in db.SIM:
        gen=torch.Generator(device="cuda").manual_seed(SEED+db.SIM.index(name))
        noise=torch.randn((144,85,128),device="cuda",generator=gen,dtype=torch.double)
        for g in (14,4):
            def get(k):
                return torch.as_tensor(db.data(home,"field",book,name,1,g,k),device="cuda")
            history,pilot,extra,y=map(get,("history","pilot","extra","answer"))
            v=torch.cat((pilot[:,:,None].expand(-1,-1,3,-1),extra),-1)
            for t in TICKS:
                r,m=[c.build(home,i,t,phase)for phase in ("read","buy")]
                label=db.label(name,1,g)
                original=s.tr.archive(home,i,t,label,purchases)["action"]
                pred=s.tr.archive(home,i,t,label,readout)["field"]
                for axis in (0,1):
                    for amp in (0.,.5,2.):
                        h,q,rec=inject(g,history,v,y,noise,axis,amp)
                        for k,a,u,buy in predict(h,q,g,r,m):
                            if amp==0.:
                                j=original[:,:,c.ACTIONS.index(a)]
                                np.testing.assert_array_equal(buy.cpu().numpy(),j)
                                ref=pred[np.arange(144)[:,None],np.arange(8),j,c.READERS.index(k)]
                                torch.testing.assert_close(u,ctr(torch.as_tensor(ref,device="cuda")))
                            result=compare(u,y,rec,axis)
                            rows.append(dict(slot=i,record=name,gap=g,clock=t,axis=axis,amp=amp,
                                reader=k,policy=a,aligned=float((buy==axis+1).double().mean()),**result))
                    print("complete",i,name,g,t,axis,flush=True)
    ar.put(home/ROOT/f"{i}.json",rows)
    print("end",i,flush=True)


def collect(home):
    data=[r for i in SLOTS for r in ar.get(home/ROOT/f"{i}.json")]
    assert len(data)==8*2*2*2*2*3*len(PAIRS)
    groups=defaultdict(list)
    names="record gap clock axis amp reader policy".split()
    for r in data:groups[tuple(r[k]for k in names)].append(r)
    out=[]
    for keys,v in sorted(groups.items()):
        assert len(v)==8 and {r["slot"]for r in v}==set(SLOTS)
        row=dict(zip(names,keys))
        for k in v[0]:
            if k in row or k=="slot":continue
            row[k]=float(np.mean([z[k]for z in v]))
        out.append(row)
        if row["amp"]==2 and row["gap"]==14 and row["clock"]=="fixed"and keys[-2]in ("Signed","Shared")and keys[-1]in ("Value","Direction"):
            print(keys[0],keys[3],keys[-2],*[round(row[k],5)for k in ("physical","instrument","aligned","unshared","bound")])
    dest=home/ROOT/"output"
    table(dest/"trials.csv",data)
    table(dest/"paired.csv",out)
    archive(home,dest,["paired.csv","trials.csv"],"shock74_")


if __name__=="__main__":
    job,slot,path=sys.argv[1:]
    assert job==ROOT
    if slot=="collect":collect(Path(path))
    else:run(Path(path),int(slot))
