"""Composition and isolation checks on old data before prospective evaluation."""
from pathlib import Path
import sys,time,torch
from . import read132 as m, dev130 as dev, opened80 as old
from .registry import ar,table
from .design80 import ctr,rms


def modified(records,edit):
    result={}
    for k,layer in records.items():
        more={u:v.clone() for u,v in layer.items()}
        more["fields"][...,m.decision.a.S,:]=edit
        more["expert"][...,m.decision.a.S,:]=-edit
        more["checks"][:]=edit
        result[k]=more
    return result


@torch.no_grad()
def trial(root,home,i,total):
    torch.set_num_threads(1)
    start=time.monotonic()
    net=m.features.anchor.anchor(home,0,"cpu")
    models={}
    for ver,mod in zip(m.VERSIONS,m.MODULES):
        if ver==118:continue
        bank=mod.tune.models(home,0,"time",m.PIN[ver],"cpu")
        models[ver]={k:bank[k]for k in mod.d.ARMS}
    # Interface check for H118 with untrained models while its source fit runs.
    torch.manual_seed(37)
    models[118]={k:m.m8.d.make(k).eval()for k in m.m8.d.ARMS}
    folder=home/m.tr.SELECTION
    policy={}
    for k in m.LABELS:
        v=k if k not in m.tr.refs.ARMS else m.tr.BASE
        f=m.tr.path(folder,v,"time",0)
        key={f.name:ar.get(f.with_suffix(".json"))["model"]}
        policy[k]=m.tr.load(folder,key,v,"time",0)
    rows=[]
    print("loaded",i,len(m.NAMES),len(m.DIAG),time.monotonic()-start,flush=True)
    for j,(p,_,g,h,q,y)in enumerate(old.studies(home,device="cpu",limit=3)):
        if j%total!=i:continue
        args=m.prepare(net,h,q,g)
        raw,scale,prior=args
        outputs=m.forecast(models,raw,scale)
        x,s,a=m.prepare(net,h[:1],q[:1,:1],g)
        single=m.forecast(models,x,s)
        discrepancy=(outputs[:1,:1]-single).abs().max()/s.max().clamp_min(1.e-22)
        data=m.tr.d.get(home,p,g,0)
        case={k:v[:len(h)]for k,v in data.items()if k not in ("history","y")}
        record={k:case for k in ("std",*m.MOVIE)}
        src,diag=m.adapt(policy,record,outputs,prior)
        base=src[:,:,m.NAMES.index(m.MAIN)]
        parts,_,s=m.tr.build(home,p,g,0,m.tr.BASE,"time")
        replay=ctr(policy[m.tr.BASE](parts).double())*s[:,None]
        replay=replay.unflatten(0,(len(s)//q.size(1),q.size(1)))[:len(h)]
        err=(base-replay).abs().max()/scale.max().clamp_min(1.e-22)
        a1,_=m.adapt(policy,modified(record,.82),outputs,prior)
        a2,_=m.adapt(policy,record,outputs*-1.,prior)
        for z,keys in ((a1,("OmitLaw","OmitBoth")),(a2,("OmitRead","OmitBoth"))):
            for key in keys:
                idx=m.NAMES.index("Q130_"+key)
                assert torch.equal(src[:,:,idx],z[:,:,idx])
        thin={u:{key:v[:1,:1]for key,v in r.items()}for u,r in record.items()}
        result,stats=m.adapt(policy,thin,single,torch.cat((a[:,:20],a[:,20:21]),1))
        dist=(result[:,:,m.NAMES.index(m.MAIN)]-base[:1,:1]).abs().max()/scale[:1,:1].max().clamp_min(1.e-22)
        for v in (dist,err,discrepancy):assert torch.isfinite(v)
        rows.append(dict(panel=p,gap=g,adapter=float(dist),comparison=float(err),source=float(discrepancy)))
        print("trial",p,g,*[round(float(v),8)for v in (dist,err,discrepancy)],flush=True)
    table(root/f"test{i}.csv",rows)
    print("end",i,time.monotonic()-start,flush=True)


if __name__=="__main__":
    job,path,i,n=sys.argv[1:]
    trial(Path(job),Path(path),int(i),int(n))
