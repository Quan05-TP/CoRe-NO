"""H329. Consolidate frozen prediction banks. Does not read the vault."""
from pathlib import Path
import time,sys,torch,numpy as np
from . import swap310 as sw,controls309 as direct,neural319 as neural,precision311 as assembly
from .registry import ar,table,save
from .report69 import archive
p,e,a=sw.p,sw.e,sw.a
STAGE="ledger329a"
INPUT=a.INPUT
PANEL=a.m.g.PANELS
N=1500
ROOT={
    306:("fit306a","e341e26432a4eb4a16eae43fe0c11477fb9ac787fedf2b8cafa5b3a537a7be78"),
    307:("local307a","24e7198cb9afa0f3acd4503905573c6d8b1b5a9733dd9cd7ef29098ae275894d"),
    309:("controls309a","3c2bc64a641b9915a72d4e32404bd5fe00a272c7e9f956ab14b512fa5f1331dc"),
    312:("audit312a","64f708b438e6568a4af3ca8c59fdd12171348eafbfaf93553ab6649b6310ed61"),
    313:("transfer313a","c47fef5b21f80f33dc7d434202628be4245bd0aedbb63a1c5f2fd4a0c27947b5"),
    314:("condition314a","df96502b78a7135f437a32105bbaa1e6fabb842823aa9d13eabd88451e64769a"),
    317:("spectra317a","4f1993a676492c3859e1b16395c40b020529d0926950279d43620f8cb67b02c5"),
    319:("neural319a","264c0c9c14bb47f1cb826453218a135d5dfee18fe528aeffea58a29caaf2fa9c"),
    323:("fusion323a","f521efbe21c7ae7fd998008f313a727d3ae4201ea7755249b0facb2474dbb910"),
    324:("transfer324a","5eb8a1d358de7ce2fd9fbabb1d0acd288dd58a0e62f4ac7dc13f3306c57b8291"),
    326:("shield326a","bc53d66dbb1dfdb07779f59c656b5c8d5997c4a74fb9ee8d6f39d6841d6d00e1"),
    328:("bulk328a","c6d32199c9e54582542277c46fbfb1a0e6b03223c154abc361d6c4dbdb80605c"),
}

def tensor(x):
    return torch.as_tensor(x,device="cuda",dtype=torch.double)


def gather(x,T):
    return x[torch.arange(len(x),device=x.device)[:,None,None],torch.arange(x.size(1),device=x.device)[None,:,None],T.long()-13].transpose(1,2)


def read(home,idm,i):
    name,key=ROOT[idm]
    root=home/name
    assert ar.stamp(root/"sealed.json")==key
    spec=ar.get(root/"sealed.json")
    d=ar.load(root/f"{i}.npz",spec["files"][str(i)])
    return spec,d


def profile(home,j,add):
    allq=[];ally=[];modes=[]
    for i in range(j,8,2):
        mass=a.JOBS[i][1]
        spec,out=read(home,306,i)
        tags=[mass+"_"+"_".join(g) for g in spec["specs"]]
        y=tensor(out["pred"])
        full=tensor(out["full"])
        clock=tensor(out["state"])[...,7].transpose(1,2)
        assert torch.equal(y,gather(full,clock))
        add(306,"Integrator",tags,y)
        add(306,"Integrator",tags,full[:,:,:2].transpose(1,2),"Clock")
        spec,d=read(home,307,i)
        aux=tensor(d["aux"])
        y=tensor(d["y"])
        age=aux[...,11]
        assert (age.long()-13==tensor(d["cost"]).argmin(3)).all()
        active=(aux[...,4]>.5)
        assert torch.equal(active[:,:,0],active[:,:,1])
        assert active.any(1).all()
        # Stability rejection and deterministic, history-only nearest
        # mask choice among the remaining candidates on the same mesh.
        ks=aux[:,:,0,9].masked_fill(~active[:,:,0],torch.inf).argmin(1)
        idx=torch.arange(N,device=y.device)
        result=gather(y,age)
        mask=active.transpose(1,2)[...,None]
        def safe(pred):
            return torch.where(mask,pred,pred[idx,:,ks][:,:,None])
        tags=[mass+"_"+rule+"_"+m for rule in spec["rules"] for m in spec["modes"]]
        fallback=(~active[:,:,0]).sum(0).tolist()
        add(307,"Profile",tags,safe(result),fallback=fallback)
        add(307,"Profile",tags,safe(y[:,:,:2].transpose(1,2)),"Clock",fallback=fallback)
        choices=list(sw.choices(aux,y))
        add(310,"Select",[mass+"_"+w[0]for w in choices],torch.stack([x[1]for x in choices],2))
        allq.append(aux);ally.append(y)
    choices=list(sw.choices(torch.cat(allq,1),torch.cat(ally,1)))
    add(310,"Select",["Any_"+w[0]for w in choices],torch.stack([x[1]for x in choices],2))


def regression(home,j,add):
    ensemble=[]
    for i in range(j,8,2):
        fam=direct.JOBS[i][1]
        sp,x=read(home,309,i)
        tags=sp["tags"][fam]
        z=tensor(x["y"])
        add(309,"Kernel",tags,z)
        sp,x=read(home,319,i)
        seed=str(neural.b.JOBS[i][1])
        tags=sp["tags"]
        z=tensor(x["y"])
        ensemble.append(z)
        add(319,"Reader",[x+"_"+seed for x in tags],z)
    add(319,"Ensemble",tags,torch.stack(ensemble).mean(0))
    add(0,"Null",["Zero"],torch.zeros_like(z[:,:,:1]))


def equipped(home,j,add):
    for i in range(j,8,2):
        sp,x=read(home,312,i)
        tags=sp["tags"]
        z=tensor(x["pred"])
        clock=tensor(x["clock"])
        raw=gather(z,clock)
        assert clock.min()>=13 and clock.max()<=18
        choice=assembly.JOBS[i][1]
        for title,sel in (("Blind","inferred"),("Loader","loader"),("Published","published")):
            k=[ii for ii,name in enumerate(tags)if sel in name]
            names=[choice+"_"+tags[r]for r in k]
            add(312,"Assembly",names,raw[:,:,k],title)
            add(312,"Assembly",names,z[:,k,:2].transpose(1,2),"Clock"if title=="Blind"else title+"Clock")
        for rid,fam in ((313,"Tangent"),(314,"Conditional"),(317,"Spectral")):
            append_modes(home,rid,i,fam,add)


def append_modes(home,rid,i,fam,add):
    sp,y=read(home,rid,i)
    tags=sp["modes"]
    ver=sp["versions"][i//2]
    names=[ver+"_"+x for x in tags]
    pred=tensor(y["pred"])
    add(rid,fam,names,pred)
    if rid==314:
        add(rid,fam,[ver+"_Transfer"],tensor(y["all"])[:,:2,None],"Clock")


def extended(home,j,add):
    for rid,fam in ((323,"Shared"),(324,"Transfer"),(326,"Shield"),(328,"Continuum")):
        for i in range(j,8,2):
            append_modes(home,rid,i,fam,add)


@torch.no_grad()
def run(root,home,i):
    torch.backends.cuda.matmul.allow_tf32=False
    start=time.perf_counter()
    j=i%2;k=PANEL[j]
    values=[];records=[]
    def add(rid,family,tags,z,info="Blind",fallback=None):
        assert z.shape==(N,2,len(tags),16),(family,z.shape,len(tags))
        assert z.isfinite().all()
        values.append(z)
        for ii,tag in enumerate(tags):
            name=str(rid)+"_"+family+"_"+tag
            if info!="Blind":name+="_"+info
            records.append(dict(name=name,id=rid,group=family,info=info,ref=tag,
                                fallback=0 if fallback is None else fallback[ii]))
    [profile,regression,equipped,extended][i//2](home,j,add)
    full=torch.cat(values,2)
    assert len(set(r["name"]for r in records))==full.size(2)
    f=root/f"{i}.npz"
    sha=save(f,y=full.cpu().numpy())
    ar.put(f.with_suffix(".json"),dict(sha=sha,source=INPUT,k=k,columns=records,seconds=time.perf_counter()-start))
    print("bank",i,k,full.shape,full.abs().max().item())
    print("end",i,flush=True)


def seal(root,home):
    files={};records=[];times=[]
    for i in range(8):
        f=root/f"{i}.npz"
        r=ar.get(f.with_suffix(".json"))
        assert r["sha"]==ar.stamp(f)and r["source"]==INPUT and r["k"]==PANEL[i%2]
        files[str(i)]=r["sha"]
        block=r.pop("columns")
        times.append(r)
        if i%2==0:
            first=block
            continue
        assert len(block)==len(first)
        for j,(d,e) in enumerate(zip(first,block)):
            fa=d.pop("fallback")
            fb=e.pop("fallback")
            assert d==e
            records.append(dict(index=len(records),bank=i//2,local=j,**d,disk=fa,elbow=fb))
    assert len(records)==len(set(r["name"]for r in records))
    table(root/"methods.csv",records)
    table(root/"times.csv",times)
    ar.put(root/"sealed.json",dict(input=INPUT,files=files,methods=ar.stamp(root/"methods.csv"),sources=ROOT))
    print("eligible",sum(t["info"]=="Blind"for t in records),"of",len(records))
    print("locked",ar.stamp(root/"sealed.json"))
    archive(home,root,["methods.csv","times.csv","sealed.json"],"pack329_")


if __name__=="__main__":
    name,path,i=sys.argv[1:]
    assert name==STAGE
    if i=="summary":seal(Path(name),Path(path))
    else:run(Path(name),Path(path),int(i))
