"""Test the value of nonidentical histories at fixed current measurements."""
from pathlib import Path
import sys,torch,time
from . import paired90 as src,history88 as net,controls85 as ref, neural_dev81 as n1
from . import transit84 as tr,rule84 as rule,bridge89 as mix,front87 as fr,transport86 as st
from .registry import ar,save,table
from .design80 import ctr,rms


def read(root,mode,g,scenario,device,part):
    f=root/f"{mode}_{scenario}_{g}.npz"
    d=ar.get(f.with_suffix(".json"))
    assert d["mode"]==mode and d["scenario"]==scenario and d["gap"]==g and d["part"]==part
    z=ar.load(f,d["sha"])
    h,q,y=map(lambda k:torch.as_tensor(z[k],device=device),("h","q","y"))
    assert h.shape==(d["n"],2,4060) and q.shape==(d["n"],75)
    v=q.repeat_interleave(2,0)[:,None]
    return h.flatten(0,1),v,y


def score(z,y,labels,g,mode,scenario,slot):
    # z [2N,1,K,16]. Paired outcomes are not passed to the reader.
    z=ctr(z[:,0]).unflatten(0,(-1,2))
    y=ctr(y)
    assert z.isfinite().all() and z.size(2)==len(labels)
    den=rms(y).sum()
    err=lambda v:rms(v-y[:,:,None]).sum((0,1))/den
    loss=err(z)
    swap=err(z.flip(1))
    change=z[:,0]-z[:,1]
    truth=y[:,0]-y[:,1]
    bound=rms(truth).sum()/den
    scale=rms(change).sum(0)/den
    extra=rms(truth[:,None]-change).sum(0)/(rms(truth).sum())
    # The angular score for constant predictions is defined to be zero.
    align=((truth[:,None]*change).mean(-1)/(rms(truth)[:,None]*rms(change))).mean(0)
    match=((truth[:,None]*change).mean(-1)>0.).double().mean(0)
    if scenario=="Unseen":
        assert scale.max()<1.e-4 and (loss>=bound-1.e-4).all()
    return [dict(gap=g,mode=mode,scenario=scenario,slot=slot,arm=k,n=len(y),
            lower=float(bound),error=float(loss[j]),swapped=float(swap[j]),move=float(scale[j]),
            contrast=float(extra[j]),cosine=float(align[j]),agreement=float(match[j]))
            for j,k in enumerate(labels)]


def setup(h,q,g):
    r=ref.linear(h,q,g)
    f,feat,s=fr.packet(h,q,g)
    c,t=st.packet(h,q,g)
    x=tuple(map(torch.cat,zip(*(tr.packet(a,b,g)for a,b in zip(h.split(3),q.split(3))))))
    return x,g,r,f,feat,c


def apply(args,chart):
    x,g,r,f,feat,c=args
    base,stats=rule.solve(*x)
    z,diag=mix.evaluate(*args,chart)
    core=x[0][:,20:,:,[7,13,19]].flatten(2,3)*x[1][:,20:,None,None]
    return (tuple("Rule_"+k for k in rule.ARM)+tuple("Stage_"+k for k in mix.NAMES)+
            tuple("Field_"+k for k in fr.NAMES)+tuple("Linear_"+k for k in ref.BASIC)+
            tuple("Spectral_"+str(j)for j in range(core.size(-2))),
            torch.cat((base,z,f[:,20:],r[:,20:].double(),core),2))


@torch.no_grad()
def run(dest,home,i,parts,device):
    torch.set_num_threads(3)
    assert parts==8
    start=time.time()
    g,m=[(g,m)for g in src.GAPS for m in src.MODES][i]
    readers=net.ch.models(home,0,"early",net.KEY,device,names=["Chart81","Path81","Even81","Attention81"])
    rows=[]
    for k in src.FAMILIES:
        h,q,y=read(home/"verify90a",m,g,k,device,"verify")
        args=setup(h,q,g)
        obs=ref.history(h,q,g)
        chart=net.chart(readers["Chart81"],obs,g)
        labels,v=apply(args,chart)
        u=n1.runset(readers,g,h,q)
        z=torch.cat((v,u),2)
        labels+=tuple(readers)+n1.ALTER
        # Qualify with just one source seed. Estimate all on the sealed run.
        result=score(z,y,labels,g,m,k,0)
        rows.extend(result)
        print(g,m,k,*(round(float(result[0][a]),6)for a in ("lower",)),
               " ".join(r["arm"]+":"+str(round(r["error"],4)) for r in sorted(result,key=lambda r:r["error"])[:3]),
               round(time.time()-start,1),flush=True)
        file=dest/f"{m}_{k}_{g}.npz"
        sha=save(file,pred=z.cpu().numpy())
        ar.put(file.with_suffix(".json"),dict(labels=labels,sha=sha))
    table(dest/f"summary{i}.csv",rows)
    print("end",i,flush=True)


if __name__=="__main__":
    job,home,slot,num,device=sys.argv[1:]
    run(Path(job),Path(home),int(slot),int(num),device)
