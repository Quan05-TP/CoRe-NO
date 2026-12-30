"""H77 score, independent Helmert reconciliation and mechanism diagnostics."""
from pathlib import Path
from collections import defaultdict
import sys
import torch,numpy as np
from . import compare77 as c,transfer77 as tr,store77 as db
from .registry import ar,save,table,SLOTS,TICKS,checked
from .reduce import cost,center,norm
from .reduce69 import calibration,frac
from .audit69 import norm2
from .report import read
from reach53.budget import configure

U=len(c.ACTIONS)
R=len(c.READERS)


def card(home,group,key):
    readout=tr.seal(home,group,"read",key)
    order=tr.seal(home,group,"buy",readout["parent"])
    book=db.inventory(home,group,readout["inputs"])
    return book,order,readout


def reduce(f,y,a):
    assert f.ndim==5 and f.shape[2:]==(3,R,16)
    n,t=a.shape[:2]
    assert a.shape==(n,t,U)
    err=cost(f-y[:,:,None,None])
    base=cost(y)
    grid=torch.cat([v.gather(2,a[...,None,None].expand(-1,-1,-1,v.size(3),2)).sum(1).transpose(1,2)
                    for v in err.split(8,3)],1)
    fixed=err[:,:,:,0]
    one=torch.nn.functional.one_hot(a[:,:,0],3).double()
    perhole=one.mean(1)
    uniform=fixed.mean(2)
    matched=(fixed*one.mean((0,1))[None,None,:,None]).sum(2)
    local=(fixed*perhole[:,None,:,None]).sum(2)
    decision=torch.cat([grid[:,0],torch.stack((uniform,matched,local),2).sum(1)],1)
    torch.testing.assert_close(grid[:,:,c.FIXED],err.sum(1).transpose(1,2))
    torch.testing.assert_close(err[:,:,:,c.READERS.index("Zero")],base[:,:,None].expand(-1,-1,3,-1))
    return dict(grid=grid,decision=decision,fixed=fixed.sum(1),target=base.sum(1),
           frequency=one.sum(1)),err


def cpu(f,y,a):
    n,t=f.shape[:2]
    err=np.stack([norm2(f[:,:,k]-y[:,:,None]) for k in range(3)],2)
    grid=np.zeros((n,R,U,2))
    for k in range(3):
        flags=(a==k).astype("d")
        grid+=np.einsum("ntid,ntj->nijd",err[:,:,k],flags)
    fixed=err[:,:,:,0].sum(1)
    frequency=np.eye(3)[a[:,:,0]].sum(1)
    matched=(fixed*(frequency.sum(0)/frequency.sum())[None,:,None]).sum(1)
    local=(fixed*(frequency/t)[:,:,None]).sum(1)
    selected=np.concatenate([grid[:,0],np.stack((fixed.mean(1),matched,local),1)],1)
    return dict(grid=grid,target=norm2(y).sum(1),decision=selected,fixed=fixed,frequency=frequency)


def verify(pack,ref):
    scale=ref["target"].sum(0)
    assert (scale>0).all()
    np.testing.assert_array_equal(pack["frequency"],ref["frequency"])
    scores=[]
    for k in ("grid","target","decision","fixed"):
        e=(pack[k]-ref[k])/scale
        scores.extend([np.max(np.abs(e)),np.max(np.abs(e.sum(0)))])
    return max(scores)


def diagnose(ctx,f,y,a,errors,signals,risk,controls):
    d=[]
    ca=[]
    bins=[]
    n,t=y.shape[:2]
    z=norm(center(y))
    i=torch.arange(n,device=f.device)[:,None]
    w=torch.arange(t,device=f.device)
    probes=tuple((k,c.POLICY)for k in (*c.NEW,"H53","Trace","AKR","BlendHalf","Average","Measured","Zero"))
    for mode,rule in probes+(("BlendHalf","GlobalLaw"),("Blend","GlobalLaw"),("Measured","GlobalLaw"),
                      ("Stratum","GlobalLaw"),("H53","GlobalLaw"),("Trace","GlobalLaw"),("AKR","GlobalLaw"),
                      ("Average","GlobalLaw"),("Recover","GlobalLaw"),("NoBase","GlobalLaw"),
                      ("Stratum","Resolve"),("FastBand","Resolve"),("SafeBand","Resolve"),
                      ("SoftBand","Resolve"),("Revisit","Resolve"),("Measured","Resolve"),("Ambient","Resolve"),
                      ("Discount","Resolve"),("Offset","Resolve"),("PastGain","Resolve"),
                      ("Blend","Design"),("Blend","Resolve"),("NoBase","Resolve"),
                      ("H53","Resolve"),("AKR","Resolve"),("Trace","Resolve"),
                      ("Average","Resolve"),("Recover","Resolve"),("Recover","Price"),("Spectrum","Price"),("NoPast","Price"),("NoTime","Price"),
                      ("Broad","Price"),("Single","Price"),("Zero","Price"),("H53","Price"),
                      ("Trace","Price"),("AKR","Price"),("Signed","Price"),("Signed","Value"),("Shared","Direction"),("H53","Dense"),
                      ("H53","Value"),("AKR","Value"),("Trace","Value"),
                      ("Shared","Along0"),("Shared","Along1"),("Replace","Direction"),
                      ("NoPhase","Value"),("NoHistory","Value"),("NoLine","Value"),
                      ("Zero","Value"),("Quarter","Along0"),("Half","Along0")):
        j=a[:,:,c.ACTIONS.index(rule)]
        reader=c.READERS.index(mode)
        u=f[i,w,j,reader]
        x=errors[i,w,j,reader,0]
        base=errors[i,w,j,c.READERS.index("H53"),0]
        info=dict(ctx,reader=mode,policy=rule)
        def project(v,kind):
            u=center(v)
            if kind=="center":return u
            m=c.h.project(u,1)
            k=c.h.project(u,2)
            return {"along0":m,"along1":k,"interaction":u-m-k,
                    "without0":u-m,"without1":u-k}[kind]
        for kind in ("center","along0","along1","interaction","without0","without1"):
            q=project(u,kind)
            r=project(y,kind)
            den=norm(r).sum()
            d.append(dict(info,component=kind,cost=frac(norm(q-r).sum(),den),
                       signed=frac((q*r).sum(),q.square().sum().sqrt()*r.square().sum().sqrt()),
                       size=frac(norm(q).sum(),den),mass=frac(den,z.sum())))
        if mode==c.PRIMARY:
            conf=signals[i,w,j]
            for kk,name in enumerate(c.conf.REFERENCES):
                ref=errors[i,w,j,c.READERS.index(name),0]
                v,k=calibration(conf[...,kk].flatten(),(x<ref).flatten(),ref.flatten(),x.flatten(),
                           z.flatten(),dict(info,reference=name))
                ca.extend(v)
                bins.extend(k)
    if controls is not None:
        for k,name in enumerate(("Far","Shift","Lag")):
            v=controls[:,:,k]
            x=center(y)
            d.append(dict(ctx,reader="Quarter",policy=name,component="center",
               cost=frac(norm(v-x).sum(),z.sum()),signed=frac((v*x).sum(),v.square().sum().sqrt()*x.square().sum().sqrt()),
               size=frac(norm(v).sum(),z.sum()),mass=1.))
    report=[]
    for id0,name in enumerate(c.train.ACTIONS):
        pred=risk[...,id0]
        truth=errors[:,:,:,0,0]
        j=a[:,:,id0]
        loss=truth[i,w,j]
        q,r=torch.triu_indices(3,3,offset=1,device=f.device)
        order=pred[:,:,q]-pred[:,:,r]
        delta=truth[:,:,q]-truth[:,:,r]
        hit=(order*delta>0.).double()+.5*(order==0.).double()
        mid=truth.mean(-1)
        best=truth.amin(-1)
        report.append(dict(ctx,method=name,paid=frac(loss.sum(),z.sum()),
           uniform=frac(mid.sum(),z.sum()),oracle=frac(best.sum(),z.sum()),
           captured=frac((mid-loss).sum(),(mid-best).sum()),
           concordance=frac((hit*(delta!=0.)).sum(),(delta!=0.).sum()),
           weighted=frac((hit*delta.abs()).sum(),delta.abs().sum()),
           **{k:float((j==p).double().mean())for p,k in enumerate(c.l.LAYOUTS)}))
    return dict(parts=d,calibration=ca,bins=bins,value=report)


@torch.no_grad()
def run(home,group,i,key):
    configure()
    book,order,readout=card(home,group,key)
    folder=tr.folder(home,group,"score")/str(i)
    tables=defaultdict(list)
    files={}
    for t in TICKS:
        for p,d,g in db.plans(group):
            label=db.label(p,d,g)
            y=db.data(home,group,book,p,d,g,"answer")
            act=tr.archive(home,i,t,label,order)
            pred=tr.archive(home,i,t,label,readout)
            c.validate(act,"buy")
            c.validate(pred,"read")
            inputs=(pred["field"],y,act["action"].astype("int64"))
            def tensor(q):return torch.as_tensor(q,device="cuda")
            f,z,a=map(tensor,inputs)
            red,err=reduce(f,z,a)
            raw={k:r.cpu().numpy()for k,r in red.items()}
            diff=verify(raw,cpu(*inputs))
            ctx=dict(slot=i,clock=t,record=p,gap=g,stride=d)
            # Additional descriptive diagnostics use all source rows.
            # Primary estimates and intervals are grouped in stats77.
            summary=diagnose(ctx,f,z,a,err,tensor(pred["signal"]),tensor(act["risk"]),
                      tensor(pred["controls"])if "controls"in pred else None)
            if p=="Vortex":
                for name,u in (("label",z),("choice",a),("output",f),("confidence",tensor(pred["signal"]))):
                    diff0=(u[:40].double()-u[40:80].double()).abs().flatten(1)
                    tables["pairs"].append(dict(ctx,role=name,equal=int((diff0.max(-1).values==0).sum()),
                        peak=float(diff0.max())))
            for k,r in summary.items():tables[k].extend(r)
            tables["checks"].append(dict(ctx,n=y.shape[0]*y.shape[1],err=diff,
                               checks=R*U+U+3,passed=int(diff<=2.e-9)))
            name=t+"_"+label
            files[name]=save(folder/(name+".npz"),**raw)
            del red,err,f,z,a,pred,act,inputs
            print("complete",i,name,diff,flush=True)
    sha={}
    for k,v in tables.items():
        table(folder/(k+".csv"),v)
        sha[k]=ar.stamp(folder/(k+".csv"))
    ar.put(folder/"proof.json",dict(group=group,key=key,slot=i,files=files,tables=sha))
    print("end",i,flush=True)


def reports(home,group,key):
    folder=tr.folder(home,group,"score")
    docs=[]
    for i in SLOTS:
        block=ar.get(folder/str(i)/"proof.json")
        assert (block["group"],block["slot"],block["key"])==(group,i,key)
        docs.append(block)
    return docs


def collect(home,group,key):
    docs=reports(home,group,key)
    root=tr.folder(home,group,"score")
    rows=defaultdict(list)
    for i,doc in enumerate(docs):
        for k,v in doc["tables"].items():
            rows[k].extend(read(root/str(i)/(k+".csv"),v))
    for k,v in rows.items():table(root/(k+".csv"),v)
    checks=rows["checks"]
    print(group,len(checks),sum(int(v["checks"])for v in checks),
           max(float(v["err"])for v in checks),flush=True)
    for t in TICKS:
        for p in db.NAMES[group]:
            vals=[r for r in rows["parts"]if r["clock"]==t and r["record"]==p
               and r["gap"]=="14"and r["stride"]=="1"and r["component"]=="center"]
            def mean(k,a):
                points=[float(r["cost"])for r in vals if r["reader"]==k and r["policy"]==a]
                assert len(points)==8
                return round(np.mean(points),6)
            print(group,p,t,*[mean(k,c.POLICY)for k in (c.PRIMARY,"H53","AKR","Trace")],
                          *[mean(k,"GlobalLaw")for k in ("BlendHalf","H53","AKR","Trace")],
                          mean("Shared","Direction"),
                          *[mean(k,"Price")for k in ("Recover","H53","AKR","Trace")],flush=True)
    print("verified",group,key,flush=True)


if __name__=="__main__":
    job,i,path,group,phase,key=sys.argv[1:]
    assert phase=="score"
    if i=="collect":collect(Path(path),group,key)
    else:run(Path(path),group,int(i),key)
