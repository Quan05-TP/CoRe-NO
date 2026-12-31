"""New conditional experiments using the two exterior arrays.
No public record is read. Stationary Gaussian increments and paired random
numbers over layouts. Identify only the best linear *mean* under a known
symmetry. Neither individual fields nor arbitrary PDEs are identified.
"""
from pathlib import Path
import sys,time,torch,numpy as np
from . import coverage136 as audit,layout74 as l,rank125 as rk
from .registry import ar,table
from .report69 import archive

SLOTS=range(8)
GAPS=(14,4)
COUNT=1024
WIDTH=(0,1,4,20,100)
ENSEMBLE=("Invisible","Diffuse","Wave","Drift")
SEED=137023000


def arrays(home,g):
    raw=rk.shell.sensor(g,0)[0]
    q=audit.layout(home,g)
    pts=q[q[:,2]==0,:2]
    assert audit.count(g,pts)["rank"]==0
    return (raw,pts)


def circular(x,z):
    return ((x==z).all(-1)|(x==-z).all(-1)).double()


def get(x):
    return torch.as_tensor(x,device="cuda",dtype=torch.double)


def magnitude(v):return v.square().mean(-1).sqrt()


def centered(v):return v-v.mean(-1,True)




def operator(X):
    # Incidence averaging maps for the 33x33 observed and 16x33 hidden
    # covariance blocks. Unidentified entries are set to zero.
    I=torch.triu_indices(33,33,device="cuda")
    i,j=I
    dest=get(l.CORE)[:,None]-X[None]
    obs=X[:,None]-X[None]
    def delay(u):return (225*u[...,0]+u[...,1]).abs().long()
    def one(h):
        a=h(obs)[i,j]
        b=h(dest).flatten()
        _,ids=torch.unique(torch.cat((a,b)),return_inverse=True)
        m=int(ids.max())+1
        n=len(a)
        V=torch.nn.functional.one_hot(ids[:n],m).double()
        V/=V.sum(0).clamp_min(1.)
        return V,ids[:n],ids[n:]
    return i,j,one(delay),one(lambda u:u.square().sum(-1).long())


def experiment(home,g,i,mode,n):
    # Use a common field draw over the union of all exterior and target sites.
    # Twenty independent repeat experiments cost fewer measurements than
    # the historical allowance and require a different sampling design.
    grids=arrays(home,g)
    union,codes=np.unique(np.vstack((*grids,l.CORE)),axis=0,return_inverse=True)
    codes=codes.reshape(-1)
    assert len(codes)==82
    x=get(union)
    diff=x[:,None]-x[None]
    dist=diff.square().sum(-1)
    ident=torch.eye(len(x),device=x.device,dtype=x.dtype)
    tag=SEED+10*i+100*g+ENSEMBLE.index(mode)
    rng=torch.Generator(device=x.device).manual_seed(tag)
    def rand(*s):return torch.rand(s,device=x.device,dtype=x.dtype,generator=rng)
    flag=rand(n)>.5
    sign=flag.double()*2.-1.
    if mode in ("Invisible","Drift"):
        offsets=rk.witness(g)
        target=get([offsets["x"],offsets["y"]])
        edge=circular(diff,target)*.42
        K=ident+sign[:,None,None]*edge
        source=2.*ident-K if mode=="Drift"else K
    else:
        angle=rand(n)*np.pi
        a=torch.stack((angle.cos(),angle.sin()),-1)
        c=diff.flatten(0,1)@a.T
        v=c.T.reshape(n,len(x),len(x))
        width=(rand(n,1,1)*5.+4.)*(g+4.)/7.
        length=1.+2.*rand(n,1,1)
        radius=(dist+v.square()*(length.square()-1.))/width.square()
        z=(-.5*radius).exp()
        if mode=="Wave":z=z*((rand(n,1,1)*.45+.12)*v).cos()
        source=K=.99*z+.01*ident
    normals=torch.randn(n,101,len(x),device=x.device,dtype=x.dtype,generator=rng)
    C=torch.linalg.cholesky(K).transpose(-1,-2)
    history=normals[:,:100]@(torch.linalg.cholesky(source).transpose(-1,-2)if mode=="Drift"else C)
    query=(normals[:,100:]@C)[:,0]
    out=torch.tensor(codes[-16:],device=x.device)
    truth=centered(query[:,out])
    return grids,truth,codes,x,history,query,K,out,flag




def index(X,row,col):
    return X.index_select(-2,row).index_select(-1,col)


def estimator(i,j,sys,XX,XT,dim):
    V,A,B=sys
    value=XX[:,i,j]@V
    K=XX.new_zeros(XX.shape)
    K[:,i,j]=value[:,A]
    K[:,j,i]=value[:,A]
    cross=value[:,B].view(-1,16,33)
    assert len(cross)==len(XX)
    ridge=(.04+3./dim**.5)*K[:,0,0]
    small=torch.linalg.eigvalsh(K)[:,0].clamp_max(0.)
    K+=torch.diag_embed((ridge-small)[:,None].expand(-1,33))
    return centered(torch.bmm(cross,torch.linalg.solve(K,XT[...,None])).squeeze(-1))


def classifier(h,q,X,g,k):
    # Binary-family control, using only the paid sites.
    # Its current query contributes its own evidence of the sign.
    w=rk.witness(g)
    r=get([w["x"],w["y"]])
    edge=circular(X[:,None]-X[None],r)*.42
    I=torch.eye(33,device=X.device,dtype=X.dtype)
    path=torch.cat((h[:,:k],q[:,None]),1)
    blocks=circular(get(l.CORE)[:,None]-X[None],r)*.42
    def answer(s):
        K=I+s*edge
        y=torch.linalg.solve(K,blocks.T)
        predictive=centered(q@y*s)
        val=-(path*torch.linalg.solve(K,path.transpose(1,2)).transpose(1,2)).sum((1,2))/2.
        return predictive,val-.5*(k+1)*torch.logdet(K)
    a,logpos=answer(1.)
    b,logneg=answer(-1.)
    prob=(logpos-logneg).sigmoid()
    return b+prob[:,None]*(a-b),prob


def simulate(home,g,i,mode,n):
    grids,truth,code,x,past,current,K,out,flag=experiment(home,g,i,mode,n)
    rows=[]
    for j,layout in enumerate(("Dense","Complete")):
        ids=torch.tensor(code[j*33:j*33+33],device=x.device)
        xyz=x[ids]
        h=past[:,:,ids]
        q=current[:,ids]
        A=index(K,ids,ids)
        B=index(K,out,ids)
        oracle=centered((B@torch.linalg.solve(A,q[...,None])).squeeze(-1))
        a,b,full,iso=operator(xyz)
        # Exact population response for the complete design.
        if j:
            values=A[:,a,b]@full[0]
            torch.testing.assert_close(values[:,full[2]].reshape(n,16,33),B,rtol=1.e-10,atol=1.e-11)
        for k in WIDTH:
            readers={"Zero":torch.zeros_like(q[:,:16]),"Oracle":oracle}
            if k:
                empirical=(h[:,:k].transpose(1,2)@h[:,:k])/k
                readers["Fit"]=estimator(a,b,full,empirical,q,k)
                readers["Isotropic"]=estimator(a,b,iso,empirical,q,k)
            if mode in ("Invisible","Drift"):
                readers["Sign"],prob=classifier(h,q,xyz,g,k)
                if j==0:assert (prob==.5).all()
            for name,y in readers.items():
                acc=""
                if name=="Sign":
                    acc=float(torch.where(prob==.5,.5,((prob>.5)==flag).double()).mean())
                true=magnitude(truth)
                diff=magnitude(truth-y)
                excess=magnitude(oracle-y)
                rows.append(dict(slot=i,gap=g,task=mode,layout=layout,windows=k,rule=name,
                   n=n,mass=float(true.sum()),err=float(diff.sum()),sq=float(diff.square().sum()),
                   excess=float(excess.square().sum()),energy=float(magnitude(oracle).square().sum()),
                   correct=acc))
    return rows



@torch.no_grad()
def run(root,home,i):
    assert torch.cuda.device_count()==1 and "A800"in torch.cuda.get_device_name()
    torch.set_num_threads(1)
    rows=[]
    start=time.monotonic()
    for g in GAPS:
        for mode in ENSEMBLE:
            rec=simulate(home,g,i,mode,COUNT)
            rows.extend(rec)
            print(g,mode,len(rec),round(time.monotonic()-start,2),flush=True)
    table(root/f"slot{i}.csv",rows)
    print("end",i,flush=True)


def summary(root,home):
    import csv
    import collections
    rows=[]
    groups=collections.defaultdict(list)
    for i in SLOTS:
        with (root/f"slot{i}.csv").open()as f:
            for v in csv.DictReader(f):
                assert int(v["slot"])==i
                rows.append(v)
                groups[tuple(v[t]for t in ("gap","task","layout","windows","rule"))].append(v)
    result=[]
    for (g,mode,layout,k,method),cases in groups.items():
        assert len(cases)==8 and len(set(v["slot"]for v in cases))==8
        def total(name):return sum(float(a[name])for a in cases)
        n=int(total("n"))
        cond=total("correct")/8 if method=="Sign"else ""
        x=np.asarray([float(v["err"])/float(v["mass"])for v in cases])
        result.append(dict(gap=g,task=mode,layout=layout,windows=k,rule=method,n=n,
            error=total("err")/total("mass"),se=x.std(ddof=1)/np.sqrt(8),
            mse=total("sq")/n,excess=total("excess")/n,available=total("energy")/n,correct=cond))
        if k=="20"and method in ("Sign","Fit","Oracle"):
            print(g,mode,layout,method,*[round(float(result[-1][t]),5)for t in ("error","mse","excess","available")],
                  round(cond,4)if method=="Sign"else "",flush=True)
    table(root/"trials.csv",rows)
    table(root/"summary.csv",result)
    archive(home,root,["trials.csv","summary.csv"],"pack137_")


if __name__=="__main__":
    root,path,num=sys.argv[1:]
    if num=="summary":summary(Path(root),Path(path))
    else:run(Path(root),Path(path),int(num))
