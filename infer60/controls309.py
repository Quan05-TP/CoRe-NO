"""H309. Direct baselines on all allowed readings on the two native grids.

For every record and kernel, use the ten regular frames to make a spatial
leave-group-out prediction. Extrapolate its temporal coefficients and
condition on the additional 75 samples without observing other requests.
Also fit a spatiotemporal Gaussian process with all 3991 readings.
"""
from pathlib import Path
import sys,torch,numpy as np
from . import local307 as p
from .registry import ar,table,save
from .report69 import archive
e=p.e
D=e.D
STAGE="controls309a"
KIND=("Ridge","RBF","Matern","Spectral")
JOBS=tuple((k,t)for t in KIND for k in e.a.m.g.PANELS)
SCALE=(.045,.075,.12,.18,.26,.36)
TEMP=("GPlinear","GPshort","GPlong","GPperiodic")
NOISE=(1.e-6,1.e-3)
AGES=p.HORIZON


def space(x,kernel,s):
    # The same basis families on either native geometry.
    d=torch.cdist(x,x)
    eye=torch.eye(len(x),device=x.device,dtype=x.dtype)
    if kernel=="RBF":v=(-.5*(d/s)**2).exp()
    elif kernel=="Matern":
        t=5.**.5*d/s
        v=(1.+t+t.square()/3.)*(-t).exp()
    else:
        a=x[:,:,None]*torch.arange(1,25,dtype=D,device=x.device)*np.pi
        f,g=a.sin().unbind(1)
        w=(torch.arange(1,25,dtype=D,device=x.device)*s*np.pi)**2
        if kernel=="Ridge":
            freq=(w[:12,None]+w[None,:12]).flatten()
            U=(f[:,:12,None]*g[:,None,:12]).flatten(1)
            v=(U/(1.+freq))@U.T
        elif kernel=="Spectral":
            U=torch.cat([f*g,(f[:,:12,None]*g[:,None,:12]).flatten(1)*.4],1)
            freq=torch.cat([2.*w,(w[:12,None]+w[None,:12]).flatten()])
            v=(U/(1.+freq).square())@U.T
        else:raise KeyError(kernel)
    return v/v.diagonal().mean()+eye*1.e-10


def time_cov(t,tag):
    d=(t[:,None]-t[None,:]).abs()
    if tag=="GPlinear":return 1.+(t[:,None]-5.)*(t[None,:]-5.)/25.+.07*(-d/4.).exp()
    if tag=="GPshort":return (-.5*(d/2.).square()).exp()
    if tag=="GPlong":
        v=d*(5.**.5/6.)
        return (1.+v+v.square()/3.)*(-v).exp()
    if tag=="GPperiodic":return (.28*d).cos()*(-.5*(d/9.).square()).exp()
    raise KeyError(tag)


def first_match(h,S,no):
    H=h[:,36:].reshape(-1,10,388)
    keep=torch.arange(388,device=h.device)%5!=2
    C=S[:388,:388]
    XX=C[keep][:,keep]
    XX.diagonal().add_(no)
    A=torch.linalg.solve(XX,C[keep][:,~keep])
    err=H[:,:,keep]@A-H[:,:,~keep]
    val=err.square().mean((1,2))/H[:,:,~keep].square().mean((1,2)).clamp_min(1.e-24)
    y=H[:,-1]-H[:,-2]
    z=(err[:,-1]-err[:,-2]).norm(dim=1)/y[:,~keep].norm(dim=1).clamp_min(1.e-12)
    return val.sqrt()+.5*z


def gp(h,q,S,no,tag):
    # Schur complement. 3880 regularly sampled readings form a Kronecker
    # block. Include the extra duplicate 36, using their actual repeated
    # frame, then predict the late packet jointly with the target contrasts.
    device=h.device
    H=h[:,36:].reshape(-1,10,388)
    first=h[:,:36]
    K=time_cov(torch.arange(1,19,device=device,dtype=D),tag)
    lam,R=torch.linalg.eigh(S[:388,:388])
    tau,V=torch.linalg.eigh(K[:10,:10])
    scale=(lam[None]*tau[:,None]+no).clamp_min(no*.99)
    sol=((V.T@H@R)/scale).flatten(1)
    i=torch.arange(388,421,device=device)
    j=torch.arange(421,437,device=device)
    pos=torch.cat([torch.arange(36,device=device),i[:9],i,i,j,j])
    steps=torch.cat([torch.zeros(36,device=device,dtype=torch.long),
             i[:9]*0-2,i*0-1,i*0,j*0-1,j*0])
    Y=[];cost=[];stepfit=[]
    for age in AGES:
        t=steps.clone()
        t[36:]+=age-1
        B=(K[t,:10]@V)[:,:,None]*(S[pos,:388]@R)[:,None,:]
        B=B.flatten(1)
        cross=(K[t][:,t]*S[pos][:,pos])-(B/scale.flatten()[None])@B.T
        cross=.5*(cross+cross.T)
        cross.diagonal().add_(no)
        L=torch.linalg.cholesky(cross[:111,:111])
        mu=sol@B.T
        ys=torch.cat([first[:,None].expand(-1,2,-1),q],2)
        diff=ys-mu[:,None,:111]
        a=torch.linalg.solve_triangular(L,diff.flatten(0,1).T,upper=False)
        nll=(a.square().sum(0).view(len(h),2)+2.*L.diagonal().log().sum()*H.square().mean((1,2))[:,None])
        B1=cross[:111,127:]-cross[:111,111:127]
        gain=torch.cholesky_solve(B1,L)
        pred=mu[:,None,127:]-mu[:,None,111:127]+diff@gain
        Y.append(pred)
        cost.append(nll)
        stepfit.append((mu[:,None,78:111]-mu[:,None,45:78]-(q[...,42:]-q[...,9:42])).norm(dim=2))
    pred=torch.stack(Y,2)
    score=torch.stack(cost,2)
    idx=torch.arange(len(h),device=h.device)[:,None]
    z=torch.arange(2,device=h.device)
    j=score.argmin(2)
    k=torch.stack(stepfit,2).argmin(2)
    return pred[idx,z,j],pred[idx,z,k],score.amin(2),j+13


def temporal(h,q,S,no):
    # Direct spatial increment, and a full-history linear dynamical model
    # with an autoregressive order fitted to the trajectory. Correct its
    # last-step forecast with the late packet's samples.
    H=h[:,36:].reshape(-1,10,388)
    a=q[...,42:]-q[...,9:42]
    X=S[388:421,388:421].clone()
    X.diagonal().add_(no)
    gain=torch.linalg.solve(X,S[388:421,421:])
    uncond=a@gain
    G=S[:388,:388].clone()
    G.diagonal().add_(no)
    P=torch.linalg.solve(G,S[:388,388:])
    chain=H.diff(dim=1)
    # Shared scalar AR(3) across all 388 sites in each record.
    L=chain.unfold(1,4,1).reshape(len(H),-1,4)
    scale=H.square().mean((1,2)).clamp_min(1.e-16)
    M=L.mT@L
    A=M[:,:3,:3]+torch.eye(3,dtype=D,device=H.device)[None]*scale[:,None,None]*(.01+no)
    w=torch.linalg.solve(A,M[:,:3,3:])
    past=chain[:,-3:]
    extrap=[]
    for t in range(11,19):
        y=(w.mT@past)
        past=torch.cat([past[:,1:],y],1)
        if t>=13:extrap.append(y[:,0]@P)
    Z=torch.stack(extrap,1)
    res=a[:,:,None]-Z[:,None,:,:33]
    age=res.norm(dim=3).argmin(2)
    ref=Z[torch.arange(len(h),device=h.device)[:,None],age]
    corr=ref[...,33:]+(a-ref[...,:33])@gain
    return uncond,corr,age+13


@torch.no_grad()
def run(root,home,i):
    k,kind=JOBS[i]
    torch.backends.cuda.matmul.allow_tf32=False
    h,q=e.a.early.inputs(home,k,e.a.INPUT)
    z=e.a.load(home,k,"consistent",e.SOURCE)
    x=z["xy"]
    t=e.a.m.tick()
    outputs=[];prices=[];ages=[];tags=[];rows=[]
    for s in SCALE:
        S=space(x,kind,s)
        for no in NOISE:
            cv=first_match(h,S,no)
            z0,y,age=temporal(h,q,S,no)
            def append(tag,predicted,score,clock):
                tags.append(f"{kind}_{tag}_{s:g}_{no:g}")
                outputs.append(predicted)
                ages.append(clock)
                prices.append(score)
            append("Increment",z0,cv[:,None].expand(-1,2),age*0-1)
            append("Autoregression",y,cv[:,None].expand(-1,2),age)
            for tag in TEMP:
                y,y2,cost,age=gp(h,q,S,no,tag)
                append(tag,y,cost,age)
                append(tag+"Delta",y2,cost,age*0-1)
        print(i,k,kind,s,len(tags),round(e.a.m.tick()-t,3),flush=True)
    pred=torch.stack(outputs,2)
    score=torch.stack(prices,2)
    clock=torch.stack(ages,2)
    idx=torch.arange(len(h),device=h.device)[:,None]
    chosen=[]
    for j,title in enumerate(("Increment","Autoregression","Likelihood")):
        keep=torch.tensor([("_"+title+"_")in a if j<2 else ("_GP"in a and "Delta_"not in a)for a in tags],device=h.device)
        sel=score.masked_fill(~keep,torch.inf).argmin(2)
        assert keep[sel].all()
        ix=(idx,torch.arange(2,device=h.device),sel)
        chosen.append(kind+"_Selected_"+title)
        outputs.append(pred[ix])
        ages.append(clock[ix])
        prices.append(score[ix])
    tags+=chosen
    t1=e.a.m.tick()-t
    y=torch.stack(outputs,2)
    assert y.isfinite().all() and y.shape==(len(h),2,len(tags),16)
    f=root/f"{i}.npz"
    sha=save(f,y=y.cpu().numpy(),clock=torch.stack(ages,2).cpu().numpy())
    ar.put(f.with_suffix(".json"),dict(panel=k,family=kind,source=e.a.INPUT,sha=sha,seconds=t1,tags=tags))
    print("end",i,flush=True)


def seal(root,home):
    files={};times=[];tags={}
    for i,(k,m)in enumerate(JOBS):
        f=root/f"{i}.npz"
        r=ar.get(f.with_suffix(".json"))
        assert r["sha"]==ar.stamp(f) and r["source"]==e.a.INPUT and (k,m)==(r["panel"],r["family"])
        todo=r.pop("tags")
        if m in tags:assert tags[m]==todo
        else:tags[m]=todo
        times.append(r);files[str(i)]=r["sha"]
    table(root/"times.csv",times)
    ar.put(root/"sealed.json",dict(files=files,tags=tags,source=e.a.INPUT))
    print("locked",ar.stamp(root/"sealed.json"))
    archive(home,root,["times.csv","sealed.json"],"pack309_")


if __name__=="__main__":
    name,path,i=sys.argv[1:]
    assert name==STAGE
    if i=="summary":seal(Path(name),Path(path))
    else:run(Path(name),Path(path),int(i))
