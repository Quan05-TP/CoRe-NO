"""Common reference stack, trained readers and matched interventions."""
import torch,sys,time
from pathlib import Path
from . import packet96 as data,controls85 as c,rule84 as r,bridge89 as b
from . import propagation93 as pr,history88 as ca,offset81 as dc,front87 as fr
from . import transport86 as trans,transit84 as tr,neural_dev80 as n0,neural_dev81 as n1
from . import review83 as n3,review91 as n9
from .registry import table,ar
from .design80 import ctr,rms
from reach53.budget import configure,clock

VERSIONS=(80,81,83,91)
MODULES=(n0,n1,n3,n9)
LEVEL=(dc.NAMES+dc.VOTE).index("Block")
LOCK="ad865172ca5f8c2e18399c8cbf30b95d0dc4f3d70729b2ecc8fce382231afa12"
ROOT="pred96a"
NAMES=tuple("R84_"+k for k in r.ARM)+trans.NAMES+fr.NAMES+tuple("P93_"+k for k in pr.NAMES)
assert len(NAMES)==89 and LEVEL==18
FIELDS=("z","unit","context","meta","previous","raw","front","fd","spectrum","pulse","prop")


def without_labels(h,q,g):
    x=tr.packet(h,q,g)
    f,fd,axis=fr.packet(h,q,g,batch=4)
    t,stats=trans.packet(h,q,g)
    p,report=pr.read(h,q,g)
    return (*x,f,fd,t,p,report)


def common(h,q,g,batch=4):
    values=map(torch.cat,zip(*(without_labels(a,b,g)for a,b in zip(h.split(batch),q.split(batch)))))
    aux=dict(zip(FIELDS,values))
    x,f,fd,t,p,hint=restore(aux)
    z,stats=r.solve(*x)
    result=torch.cat((z,t[:,20:],f[:,20:],p[:,20:]),2)
    assert result.size(2)==len(NAMES)
    aux.update(pred=ctr(result),statistics=stats)
    assert all(v.isfinite().all()for v in aux.values())
    return aux


def restore(aux):
    *x,f,fd,t,p,hint=[aux[k]for k in FIELDS]
    return x,f,fd,t,p,hint


def linear(h,q,g):
    legacy=c.linear(h,q,g)
    levels=torch.cat([dc.offsets(a,b,g)for a,b in zip(h.split(24),q.split(24))])
    return dict(legacy=legacy,level=levels)


def as_torch(items,device):
    return {k:torch.as_tensor(v,device=device)for k,v in items.items()}


def base_model(home,slot,clk,keys,device,legacy=False):
    # Legacy readers have only two clocks. Use the fixed reader in
    # every early comparison and identify that fact in its metadata.
    other="fixed"if clk=="early"else clk
    banks={v:a.tune.models(home,slot,clk,keys[v],device)
           for v,a in zip(VERSIONS,MODULES) if v in keys}
    if legacy:
        assert device=="cuda"and clk!="early"
        banks[0]=c.c.build(home,slot,other,"read")
    return banks


def raw_neural(models,h,q,g,raw=None):
    out=[]
    names=()
    chart=None
    for v,mod in zip(VERSIONS,MODULES):
        if v not in models:continue
        obj=models[v]
        if v in (80,81):
            z=mod.runset(obj,g,h,q)
            tag=tuple(obj)+mod.ALTER
            if v==81:
                chart=ca.chart(obj["Chart81"],c.history(h,q,g),g)
                ref=z[:,:,tag.index("Chart81")]
                discrepancy=((chart[:,20:]-ref).abs().amax()/
                             ref.abs().amax().clamp_min(1.e-25))
                if not discrepancy<.01:raise ValueError(("chart mismatch",float(discrepancy)))
        else:
            inputs=mod.prepare(h,q,g)if raw is None else raw[v]
            z=mod.runset(obj,*inputs)
            tag=tuple(obj)+mod.ALT
        assert z.isfinite().all() and z.shape==(*q.shape[:2],len(tag),16)
        out.append(z)
        names+=tuple(f"N{v}_"+k for k in tag)
    assert chart is not None
    return names,torch.cat(out,2),chart


def combine(models,h,q,g,lin,aux,cache=None):
    names,z,chart=raw_neural(models,h,q,g,cache)
    x,f,fd,t,p,hint=restore(aux)
    zz,stats=b.evaluate(x,g,lin["legacy"],f,fd,t,chart)
    assert zz.isfinite().all()
    tags=names+tuple("H89_"+k for k in b.NAMES)
    raw=torch.cat((z,zz),2)
    offset=lin['level'][...,LEVEL,None,None]
    pred=ctr(raw)+offset
    q0=[j for j,k in enumerate(tags)if k.startswith(("N80_","N81_"))]
    pred[:,:,q0]=raw[:,:,q0]
    return tags,dict(pred=pred,chart=chart,diagnostics=stats)


def assign(home,slot,N):
    # Greedy split by history count to balance the duration of state fits.
    load=[0]*N
    for row in sorted(data.plans(home),key=lambda v:(-v[3],v[1])):
        k=load.index(min(load))
        load[k]+=row[3]
        if slot==k:yield row


def forecast(path,key,row,stacks,slot,device):
    group,tag,g,n,t,sha=row
    # Externally attached buffers are validated before each readout.
    records=[]
    for stage in ("linear","common"):
        dest=data.path(path,group,tag,stage)
        x,y=data.load(dest,key,sha)
        records.append(as_torch(y,device))
    lin,aux=records
    h,q=data.read(path.parent,key,row,device)
    stuff={v:m.prepare(h,q,g)for v,m in zip(VERSIONS[2:],MODULES[2:])}
    for clk in data.CLOCKS:
        net=stacks[clk]
        fname=data.path(path,group,tag,"neural",slot,clk)
        if not data.done(fname,key,sha):
            cursor=clock(device)
            names,res=combine(net,h,q,g,lin,aux,stuff)
            elapsed=clock(device)-cursor
            data.write(fname,key,sha,res,names=names,clock=clk,slot=slot,seconds=elapsed)
        if clk=="early":continue
        f=data.path(path,group,tag,"old",slot,clk)
        if not data.done(f,key,sha):
            cursor=clock(device)
            old=c.raw(h,q,g,net[0],lin["legacy"],batch=8)
            elapsed=clock(device)-cursor
            data.write(f,key,sha,dict(pred=old.double()),names=c.NAMES,clock=clk,
                       slot=slot,seconds=elapsed)
    print("predictions",tag,slot,flush=True)


@torch.no_grad()
def run(root,home,slot,stage,key91,N):
    path=home/root
    assert root==ROOT and stage in ("linear","common","neural")
    assert 0<=slot<N
    device="cpu"if stage=="linear"else"cuda"
    if device=="cuda":
        assert torch.cuda.device_count()==1 and "A800"in torch.cuda.get_device_name()
        configure()
    else:torch.set_num_threads(2)
    keys={**data.MODELS,91:key91}
    start=time.time()
    if stage=="neural":
        assert N==8
        model={clk:base_model(home,slot,clk,keys,device,clk!="early")for clk in data.CLOCKS}
        for row in data.plans(home):
            forecast(path,LOCK,row,model,slot,device)
            print("reader",row[1],slot,round(time.time()-start,2),flush=True)
    else:
        for row in assign(home,slot,N):
            group,tag,g,n,t,sha=row
            f=data.path(path,group,tag,stage)
            if data.done(f,LOCK,sha):continue
            h,q=data.read(home,LOCK,row,device)
            tick=clock(device)
            if stage=="common":
                out=common(h,q,g)
                names=NAMES
            else:
                out=linear(h,q,g)
                names=c.BASIC
            elapsed=clock(device)-tick
            data.write(f,LOCK,sha,out,names=names,slot=slot,seconds=elapsed)
            print("ready",stage,tag,slot,n,t,round(time.time()-start,3),flush=True)
    print("end",stage,slot,flush=True)


if __name__=="__main__":
    root,slot,home,stage,key,N=sys.argv[1:]
    run(root,Path(home),int(slot),stage,key,int(N))
