"""H344. Paired draws of both training seeds and source coefficients."""
from . import score343 as s
from .registry import ar,table
from .report69 import archive
from pathlib import Path
import torch,numpy as np,sys,csv
STAGE="boot344a"
LOCK="e96665d9a59eb0c7e60e878be691306807deac23d32150c9004e5a614d071e93"
R=10000
SEED=618877
def samples():
    a=np.random.default_rng(SEED)
    W=np.empty((40,R+1,96),dtype=float)
    W[:,0]=1.
    for j in range(5):
        for ic in ("diagonal","square"):
            z=a.multinomial(96,np.full(96,1./96.),size=R)
            for k,entry in enumerate(s.JOBS):
                if entry[1]==ic:W[8*j+k,1:]=z
    U=np.concatenate([np.ones((1,8)),a.multinomial(8,np.full(8,1./8.),size=R)],0)
    return s.a.gpu(W),s.a.gpu(U)/8.

def stats(values,seeds,pool,which):
    # values [1+R,methods], seeds [seeds,methods].
    rival=values[:,which]
    v,idx=rival.min(1)
    diff=v-values[:,s.PRIMARY]
    lo,hi,b,h=torch.quantile(diff[1:],diff.new_tensor([.025,.975,.00625,.99375])).tolist()
    k=which[int(idx[0])]
    return dict(pool=pool,rival=s.ALTS[k],ours=float(values[0,s.PRIMARY]),other=float(v[0]),
        gain=float(diff[0]),percent=float(diff[0]/v[0]*100.),low=lo,high=hi,low4=b,high4=h,
        reselected=float((idx[1:]!=idx[0]).double().mean()),
        wins=int((seeds[:,s.PRIMARY]<seeds[:,k]).sum()),positive=float((diff[1:]>0).double().mean()))

def calc(num,den,fixed,axis,t,W,U):
    n=s.a.gpu(num[:,:,axis,:,:,t]).permute(1,2,0,3).contiguous()
    d=s.a.gpu(den[:,:,t])
    h=s.a.gpu(fixed[:,:,:,t])
    D=(W@d[...,None]).squeeze(-1)
    A=(W@n.flatten(2)).reshape(40,R+1,8,s.N)/D[...,None,None]
    b=(W@h)/D[...,None]
    a=(A*U[None,:,:,None]).sum(2)
    first=torch.cat([A[:,0],b[:,0,None].expand(-1,8,-1)],2)
    # Verify the initial 12 draws by expanding repeated indices directly.
    check=[]
    for k in range(1,13):
        z=torch.arange(8,device=W.device).repeat_interleave((U[k]*8).long())
        for i in (k*3%40,32+k%8):
            x=torch.arange(96,device=W.device).repeat_interleave(W[i,k].long())
            eq=torch.cat([n[i,x].sum(0)[z].mean(0),h[i,x].sum(0)]) / d[i,x].sum()
            got=torch.cat([a[i,k],b[i,k]])
            check.append(float(((eq-got).abs()/(1.+got.abs())).max()))
    return torch.cat([a,b],2),first,max(check)

@torch.no_grad()
def run(root,home,i):
    torch.backends.cuda.matmul.allow_tf32=False
    directory=home/s.STAGE
    assert ar.stamp(directory/"sealed.json")==LOCK
    doc=ar.get(directory/"sealed.json")
    assert doc["methods"]==list(s.ALTS)and doc["source"]==s.LOCK
    num,den,base,*_=s.collect(directory,doc["files"])
    W,U=samples()
    if i<6:
        axis,t=divmod(i,3)
    else:
        axis,t=i-6,0
        # Same paired source draws, training seeds held fixed instead.
        U.fill_(1./8.)
    score,first,error=calc(num,den,base,axis,t,W,U)
    assert error<1.e-11
    rows=[]
    pools={"All":range(len(s.ALTS)),"Learned":range(s.N),"Fixed":range(s.N,len(s.ALTS)),
           **{mode:[s.ALTS.index(mode)]for mode in ("Common","Split","Span","Conditional","Guard","330_Profile","333_Pullback")}}
    for part,indices in s.groups().items():
        v=score[indices].mean(0)
        f=first[indices].mean(0)
        for name,ids in pools.items():
            d=stats(v,f,name,[j for j in ids if j!=s.PRIMARY])
            rows.append(dict(resampling="joint"if i<6 else "source",axis=s.AXES[axis],part=part,
                        metric=("shape","raw","level")[t],**d))
    ar.put(root/f"{i}.json",dict(source=LOCK,rows=rows,maximum=error))
    print("end",i,flush=True)

def seal(root,home):
    d=[ar.get(root/f"{i}.json")for i in range(8)]
    rows=[r for v in d for r in v["rows"]]
    ref=list(csv.DictReader((home/s.STAGE/"ranks.csv").open()))
    compare={(r["part"],r["metric"],r["axis"],r["pool"]):r for r in ref}
    v=0.
    for r in rows:
        key=r["part"],r["metric"],r["axis"],r["pool"]
        if key in compare:
            z=compare[key]
            v=max(v,*[abs(float(z[k])-r[k])for k in ("ours","other","gain")])
        if r["resampling"]=="joint"and r["part"]=="Pooled"and r["metric"]!="level"and r["pool"]in ("All","Fixed","Learned","Common"):
            print(r["axis"],r["metric"],r["pool"],r["rival"],r["wins"],*(round(r[k],9)for k in ("gain","low","high")))
    assert v<1.e-9
    table(root/"compare.csv",rows)
    ar.put(root/"sealed.json",dict(source=LOCK,report=ar.stamp(root/"compare.csv"),seed=SEED,repeats=R,
        discrepancy=v,check=max(v["maximum"]for v in d)))
    print("locked",ar.stamp(root/"sealed.json"))
    archive(home,root,["compare.csv","sealed.json"],"pack344_")


if __name__=="__main__":
    name,path,i=sys.argv[1:]
    assert name==STAGE
    if i=="summary":seal(Path(name),Path(path))
    else:run(Path(name),Path(path),int(i))
