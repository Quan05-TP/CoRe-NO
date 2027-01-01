"""H343. Score locked Directional and baselines after bc4aa736099ad08935a69e4db9456d6a04c84081."""
from . import train342 as b,score335 as s
from .registry import ar,table,save
from .report69 import archive
import torch,sys,numpy as np,csv
from pathlib import Path
a=b.a
STAGE="score343a"
LOCK="015ecc2806aaf70dee8d9b08e0e000c6447d95e1804c9054f870c35c47cc6a1f"
AXES=b.AXES
LEARN=b.TYPES
FIXED=a.MODES+("Zero",)
ALTS=LEARN+FIXED
TARGET="Directional"
PRIMARY=ALTS.index(TARGET)
N=len(LEARN)
TAGS=a.TEST
JOBS=a.w.JOBS
D=torch.double

def verify(home):
    root=home/b.STAGE
    assert ar.stamp(root/"sealed.json")==LOCK
    meta=ar.get(root/"sealed.json")
    assert meta["ledger"]==ar.stamp(root/"budget.csv")and meta["source"]==b.LOCK
    assert meta["methods"]==list(LEARN)and meta["axes"]==list(AXES)and meta["seeds"]==list(b.SEEDS)
    assert len(set(ALTS))==len(ALTS)
    return root,meta

def decompose(p,y):
    d=p[:,:,a.BASIS]-p[:,:,6:7]
    e=y-p[:,:,6]
    dc=a.C(d)
    U,W,T=torch.linalg.svd(dc,full_matrices=False)
    active=W>W[...,:1]*1.e-6
    rem=(a.C(e)[...,None,:]@T.mT).squeeze(-2)
    norm=a.n(a.C(e))
    outside=(rem*(~active)).norm(dim=-1)
    loc=dc.norm(dim=-1).quantile(.65,dim=2).clamp_min(a.n(a.C(p[:,:,6]))*1.e-8)
    # For a scaled coefficient cap, the support along e cannot exceed
    # cap * ||D e_unit||. Also report a full response span oracle.
    proj=(dc@a.C(e).unsqueeze(-1)).squeeze(-1)/norm[...,None]
    lower=(norm-2.*proj.abs().amax(-1)).clamp_min(0.)
    level=d.mean(-1)*4.
    cm=e.mean(-1)*4.
    def ratio(x,y):return float(x.sum()/y.sum().clamp_min(1.e-25))
    return dict(rank=float(active.double().sum(-1).mean()),scale=ratio(loc,norm),
        left=ratio(outside,norm),lower=ratio(lower,norm),
        level_left=ratio((cm.abs()-2.*level.abs().amax(-1)).clamp_min(0.),cm.abs()),
        hit=float(((level.amin(-1)<=cm)&(cm<=level.amax(-1))).double().mean()))

def assert_model(home,i,blob,meta):
    root=home/b.STAGE
    rows=list(csv.DictReader((root/"budget.csv").open()))
    train,dev,z,real=b.load(home)
    assert torch.equal(train[0].mean(0),a.gpu(blob["mu"]).float())
    for data in (dev,z,real):
        data[0]=((data[0]-a.gpu(blob["mu"]).float())/a.gpu(blob["std"]).float()).clamp(-6.,6.)
    inputs=[b.pack(*d[:3])for d in (dev,z,real)]
    error=[];check=[]
    for j,kind in enumerate(LEARN):
        net=b.Read(z[0].size(1),kind).cuda()
        for ia,axis in enumerate(AXES):
            q=next(t for t in rows if t["method"]==kind and t["axis"]==axis and int(t["seed"])==b.SEEDS[i])
            weights=ar.load(root/q["name"],q["sha"])
            net.load_state_dict({k:torch.as_tensor(v,device="cuda")for k,v in weights.items()})
            val,sim,pub=[b.restore(net(*args),*x[1:3])for args,x in zip(inputs,(dev,z,real))]
            r=b.metrics(val,dev[3])
            check.append(abs(r[-1]-float(q["validation"])))
            for key,out in [("pred",sim),("real",pub)]:
                diff=(out-a.gpu(blob[key][ia*N+j])).abs().max()
                error.append(float(diff))
    assert max(error)<1.e-7 and max(check)<1.e-4
    return max(error),max(check)


@torch.no_grad()
def run(root,home,i):
    torch.backends.cuda.matmul.allow_tf32=False
    tr,m=verify(home)
    blob=ar.load(tr/f"{i}.npz",m["files"][f"{i}.npz"])
    audit=assert_model(home,i,blob,m)
    test=a.gpu(blob["pred"]).reshape(2,N,5,8,96,2,16)
    real=a.gpu(blob["real"]).reshape(2,N,2,1500,2,16)
    spec=a.fetch(home)
    records=[];diag=[]
    def one(P,Y,H):
        assert P.shape[2]==144 and H.shape[:2]==(2,N)
        v=torch.cat([P,torch.zeros_like(P[:,:,:1])],2)
        cols=[]
        for ia in range(2):
            p=torch.cat([H[ia].permute(1,2,0,3),v],2)
            err,base=s.errors(p,Y)
            cols.append(err.sum(1))
        return torch.stack(cols),base.sum(1)
    for j,kind in enumerate(TAGS):
        for k,(mesh,ic,law)in enumerate(JOBS):
            P=a.read(home,spec,k,10+j)[0]
            key=f"vault_{k}_{j}.npz"
            Y=a.gpu(ar.load(home/a.w.STAGE/key,spec[a.w.STAGE][key])["Y"])
            records.append(one(P,Y,test[:,:,j,k]))
            if i==0:diag.append(dict(task=kind,mesh=mesh,basis=ic,law=law,**decompose(P,Y)))
    num,den=[torch.stack(v)for v in zip(*records)]
    publ=[]
    for k,mesh in enumerate(s.PANELS):
        P=a.public(home,k)[0]
        Y=s.truth(home,k)
        z1,z2=one(P,Y,real[:,:,k])
        pub=z1.sum(1)/z2.sum(0)
        publ.append(pub)
        if i==0:diag.append(dict(task="public",mesh=mesh,basis="data",law="release",**decompose(P,Y)))
    assert num.shape==(40,2,96,len(ALTS),3)
    sha=save(root/f"{i}.npz",num=num[:,:,:,:N].cpu().numpy(),den=den.cpu().numpy(),real=torch.stack(publ).cpu().numpy(),
             fixed=num[:,0,:,N:].cpu().numpy()if i==0 else np.zeros(0))
    ar.put(root/f"{i}.json",dict(source=LOCK,sha=sha,diag=diag,error=audit[0],selection=audit[1]))
    print("end",i,flush=True)


def collect(root,meta=None):
    rows=[];files={};diags=[];check=[]
    for i in range(8):
        key=str(i)
        spec=ar.get(root/f"{i}.json")
        assert spec["source"]==LOCK
        files[key]=spec["sha"]
        if meta is not None:assert meta[key]==files[key]
        block=ar.load(root/f"{i}.npz",files[key])
        if i==0:fixed=block["fixed"];den=block["den"]
        else:assert np.array_equal(block["den"],den)
        rows.append((block["num"],block["real"]))
        check.append(dict(seed=b.SEEDS[i],maximum=spec["error"],validation=spec["selection"]))
        diags+=spec["diag"]
    num,real=[np.stack(v)for v in zip(*rows)]
    return num,den,fixed,real,files,diags,check

def groups():
    d={"Pooled":np.arange(40)}
    for j,tag in enumerate(TAGS):d[tag]=np.arange(8*j,8*j+8)
    for law in ("wave","heat"):d[law]=np.array([j for j in range(40)if JOBS[j%8][2]==law])
    return d

def seal(root,home):
    num,den,fixed,real,files,diags,check=collect(root)
    learned=num.sum(3)/den.sum(1)[None,:,None,None,:]
    other=fixed.sum(1)/den.sum(1)[:,None,:]
    allx=np.concatenate([learned,np.broadcast_to(other[None,:,None],(8,40,2,len(FIXED),3))],3)
    assert np.allclose(allx[:,:,:,-1,:2],1.)
    assert np.allclose(real[:,:,:,-1,:2],1.)
    raw=[];rank=[];seeds=[];cell=[]
    def report(data,group):
        for axis,label in enumerate(AXES):
            A=data[:,axis]
            avg=A.mean(0)
            for j,method in enumerate(ALTS):
                raw.append(dict(part=group,axis=label,method=method,shape=avg[j,0],raw=avg[j,1],level=avg[j,2]))
                if j<N:
                    for k in range(8):seeds.append(dict(part=group,axis=label,method=method,seed=b.SEEDS[k],
                                  shape=A[k,j,0],raw=A[k,j,1],level=A[k,j,2]))
            for t,metric in enumerate(("shape","raw","level")):
                for pool,idx in (("Learned",range(N)),("All",range(len(ALTS))),("Common",[0]),("Fixed",range(N,len(ALTS)))):
                    ids=[i for i in idx if i!=PRIMARY]
                    rival=ids[int(avg[ids,t].argmin())]
                    x=avg[PRIMARY,t];y=avg[rival,t]
                    rank.append(dict(part=group,axis=label,pool=pool,metric=metric,ours=x,rival=ALTS[rival],other=y,
                        wins=int((A[:,PRIMARY,t]<A[:,rival,t]).sum()),rank=1+int((avg[ids,t]<x).sum()),gain=y-x,
                        percent=100.*(y-x)/y))
                    if group in ("Pooled","Disk","Elbow")and pool=="All"and t<2:
                        print(group,label,metric,round(x,10),ALTS[rival],round(y,10),round(100.*(y-x)/y,3))
    for j,(k,ic,law) in enumerate(JOBS*5):
        for ax,axis in enumerate(AXES):
            for r,mode in enumerate(ALTS):
                x=allx[:,j,ax,r].mean(0)
                cell.append(dict(kind=TAGS[j//8],mesh=k,source=ic,law=law,axis=axis,method=mode,
                             shape=x[0],raw=x[1],level=x[2]))
    for group,ids in groups().items():report(allx[:,ids].mean(1),group)
    for j,name in enumerate(s.PANELS):report(real[:,j],name)
    report(real.mean(1),"Public")
    data={"cells.csv":cell,"results.csv":raw,"ranks.csv":rank,"replicate.csv":seeds,"span.csv":diags,"check.csv":check}
    for path,rows in data.items():table(root/path,rows)
    ar.put(root/"sealed.json",dict(files=files,source=LOCK,methods=ALTS,primary=TARGET,outputs={k:ar.stamp(root/k)for k in data}))
    print("locked",ar.stamp(root/"sealed.json"))
    archive(home,root,[*data,"sealed.json"],"pack343_")


if __name__=="__main__":
    name,path,i=sys.argv[1:]
    assert name==STAGE
    if i=="summary":seal(Path(name),Path(path))
    else:run(Path(name),Path(path),int(i))
