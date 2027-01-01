"""Thermal inverse. Separate tilt of the likelihood, propagation uncertainty and field decisions."""
from pathlib import Path
import sys,math,csv,json
import numpy as np
import torch
from . import atlas374 as a,heat372 as h
from .mesh303 import tick
from .registry import ar,save,table
from .report69 import archive
ROOT="thermal375a"
LOCK="1eb26381c438ccca55bda29a2ff113a2e81ebd1ddf9815a3e7d2c185c9da2055"
K=a.K
M=K*K
SAMPLES=2048
LAYOUTS=((2,),(2,5),(1,2),(1,2,3,4))
NAMES=("Naive","Ambient","Free","Map","Pick","FreeMean","FreeMedian","Mean","Median")
PRIMARY="Median"
gpu=h.gpu
def checkroot(home):
    p=home/a.ROOT/"sealed.json"
    assert ar.stamp(p)==LOCK
    return ar.get(p)["records"]
def calibration(home,day):
    # No reliance on offset, regime, seed, file order or trial ID in the features.
    p=h.checked(home,"data/calibration.jsonl")
    rows={k:[]for k in LAYOUTS}
    for j,line in enumerate(p.read_text().splitlines()):
        q=json.loads(line)
        if q["calibration_date"][:10]!=h.DATES[day]:continue
        ids=tuple(int(r)for r in q["sensor_ids"])
        assert ids in rows and np.allclose(q["sensor_points_m"],[h.SENS[k-1]for k in ids])
        assert np.array_equal(np.asarray(q["time_h"]),np.arange(73))
        obs=np.asarray(q["observed_temperature_C"])
        assert obs.shape==(73,len(ids))and np.max(np.abs(obs[0]-20.))<1.e-8
        rows[ids].append((j,float(q["noise_sigma_K"]),obs[1:].flatten()-20.))
    assert all(len(v)==150 for v in rows.values())
    return rows

def table1(z):
    # Value and derivative in log-material coordinates.
    v=[torch.ones_like(z),z]
    dv=[torch.zeros_like(z),torch.ones_like(z)]
    for i in range(2,K):
        dv.append(2*v[-1]+2*z*dv[-1]-dv[-2])
        v.append(2*z*v[-1]-v[-2])
    p=gpu(range(K))
    d=torch.cos(math.pi*p[:,None]*p[None,:]/(K-1))*2./(K-1)
    d[[0,-1],:]*=.5
    d[:,[0,-1]]*=.5
    return torch.stack(v,-1)@d,torch.stack(dv,-1)@d
def coefficients(t,gradient=False):
    n=len(t)
    if gradient:
        x,dx=table1(t[:,0])
        y,dy=table1(t[:,1])
        W=(x[:,:,None]*y[:,None,:]).flatten(1)
    else:W=a.interp(t[:,:2])
    u=torch.stack([torch.ones_like(t[:,0]),5*t[:,2],.20*t[:,3]],1)
    mix=lambda v,w:(v[:,:,None]*w[:,None,:]).flatten(1)
    m=mix(u,W)
    if not gradient:return m
    px=(dx[:,:,None]*y[:,None,:]).flatten(1)
    py=(x[:,:,None]*dy[:,None,:]).flatten(1)
    z=torch.zeros_like(W)
    return m,torch.stack([mix(u,px),mix(u,py),torch.cat([z,5*W,z],1),torch.cat([z,z,.2*W],1)],1)
def compressor(f,kind):
    # Columns of Q are physical response coordinates. One basis for all statistical decisions.
    raw=f.transpose(0,1).reshape(3*M,-1).contiguous()
    # Resolve the small temperature responses from the residual itself.
    # Orthogonalization after each block avoids squaring the condition number twice.
    q=raw.new_zeros((raw.shape[1],0))
    residual=raw
    for it in range(3):
        d,x=torch.linalg.eigh(residual@residual.T)
        k=d>1.e-12*d[-1]
        x=residual.T@x[:,k].flip(1)
        if x.shape[1]>112:x=x[:,:112]
        q=torch.linalg.qr(torch.cat([q,x],1),mode="reduced").Q
        residual=raw-(raw@q)@q.T
        if float(residual.abs().max())<1.e-7:break
    basis=raw@q
    mx=float((raw-basis@q.T).abs().max())
    assert mx<4.e-5,(kind,mx)
    return basis,q.T.contiguous(),(kind,mx,q.shape[1])
def limits():
    return gpu([-1.,-1.,-2.,-2.5]),gpu([1.,1.,2.,2.5])
def loss(t,A,Y,noise,prec):
    pred=coefficients(t)@A
    return ((pred-Y)/noise[:,None]).square().sum(1)+(t.square()*prec).sum(1)
def search(A,Y,noise,nfree,prior):
    n0=len(Y)
    # Same 17 starting coefficients and trust updates for all models, all trials.
    u=gpu([-.75,-.25,.25,.75])
    k,h1=torch.meshgrid(u,u,indexing="ij")
    start=torch.cat([a.normalized(gpu([[10.,10.]])),torch.stack([k.flatten(),h1.flatten()],1)],0)
    count=len(start)
    Y=Y.repeat_interleave(count,0)
    noise=noise.repeat_interleave(count,0)
    n=len(Y)
    z=torch.cat([start,gpu([[0.,0.]]).expand(count,2)],1).repeat(n0,1)
    prec=gpu([0,0,1,1])*float(prior)
    lo,hi=limits()
    eye=torch.eye(nfree,device=z.device,dtype=z.dtype)
    lam=torch.full_like(noise,.0001)
    cost=loss(z,A,Y,noise,prec)
    for it in range(42):
        val,jac=coefficients(z,True)
        J=(jac[:,:nfree]@A)/noise[:,None,None]
        H=J@J.transpose(1,2)+prec[:nfree].diag()
        g=(J@(((val@A-Y)/noise[:,None]).unsqueeze(-1))).squeeze(-1)+z[:,:nfree]*prec[:nfree]
        hess=H+eye*(H.diagonal(dim1=1,dim2=2)*lam[:,None]+1.e-8)[:,None,:]
        step=torch.linalg.solve(hess,g[:,:,None]).squeeze(-1)
        p=z.clone()
        p[:,:nfree]-=step
        p=p.clamp(lo,hi)
        altered=loss(p,A,Y,noise,prec)
        yes=altered<cost
        z=torch.where(yes[:,None],p,z)
        lam=torch.where(yes,lam*.35,lam*5).clamp(1.e-11,1.e10)
        cost=torch.minimum(cost,altered)
    idx=cost.reshape(n0,count).argmin(1)+torch.arange(n0,device="cuda")*count
    z=z[idx];noise=noise[idx];cost=cost[idx]
    _,jac=coefficients(z,True)
    J=(jac[:,:nfree]@A)/noise[:,None,None]
    H=J@J.transpose(1,2)+prec[:nfree].diag()
    return z,H,cost
def proposal(A,Y,noise,mode,nfree,seed):
    z,H,_=mode
    lo,hi=limits()
    n=len(z)
    # Precision H. Transform a row white noise vector x to x L^{-1} for H=L L'.
    H=H+1.e-9*torch.eye(nfree,dtype=z.dtype,device="cuda")
    L=torch.linalg.cholesky(H)
    T=torch.linalg.inv(L)
    q=torch.quasirandom.SobolEngine(nfree+1,scramble=True,seed=seed).draw(SAMPLES,dtype=torch.float64).cuda()
    eta=math.sqrt(2.)*torch.erfinv((2*q[:,:nfree]-1).clamp(-.9999999999,.9999999999))
    scales=gpu([1.,2.,4.])
    probs=gpu([.60,.30,.10])
    s=scales[torch.bucketize(q[:,-1].contiguous(),probs.cumsum(0)[:-1])]
    e=eta*s[:,None]
    vals=z[:,None].repeat(1,SAMPLES,1)
    vals[:,:,:nfree]+=e@T
    ok=((vals>=lo)&(vals<=hi)).all(2)
    vals=vals.clamp(lo,hi)
    logpdf=torch.logsumexp(probs.log()-nfree*scales.log()-.5*e.square().sum(1,keepdim=True)/scales.square(),1)
    logpdf=logpdf-.5*nfree*math.log(2.*math.pi)+L.diagonal(dim1=1,dim2=2).log().sum(1)[:,None]
    logprior=-2*math.log(2.)-.5*vals[:,:,2:].square().sum(2)
    for lim in (2.,2.5)[:nfree-2]:
        logprior-=.5*math.log(2*math.pi)+math.log(math.erf(lim/math.sqrt(2)))
    v=coefficients(vals.flatten(0,1))
    err=(v@A).reshape(n,SAMPLES,-1)-Y[:,None]
    ll=-.5*err.square().sum(2)/noise[:,None].square()
    raw=(ll+logprior-logpdf).masked_fill(~ok,-torch.inf)
    assert torch.isfinite(raw.max(1).values).all()
    weights=raw.softmax(1)
    mass=raw.logsumexp(1)-math.log(SAMPLES)
    return v.reshape(n,SAMPLES,-1),weights,mass,1./weights.square().sum(1)
def ways(A,Y,noise):
    naive=search(A,Y,noise,2,False)
    ambient=search(A,Y,noise,3,False)
    free=search(A,Y,noise,4,False)
    tight=search(A,Y,noise,3,True)
    reg=search(A,Y,noise,4,True)
    pa,wa,za,ea=proposal(A,Y,noise,tight,3,15331)
    pf,wf,zf,ef=proposal(A,Y,noise,reg,4,15341)
    pr=torch.sigmoid(zf-za)
    pt=torch.stack([naive[0],ambient[0],free[0],reg[0],torch.where(pr[:,None]>.5,reg[0],tight[0])],1)
    points=coefficients(pt.flatten(0,1)).reshape(len(pt),5,-1)
    combined=torch.cat([pa,pf],1)
    weights=torch.cat([(1.-pr[:,None])*wa,pr[:,None]*wf],1)
    fit,der=coefficients(free[0],True)
    J=der@A/noise[:,None,None]
    gram=J@J.transpose(1,2)
    sv=torch.linalg.svdvals(J)
    statistics=torch.stack([pr,ea,ef,sv[:,0],sv[:,-1],free[2],ambient[2],naive[2]],1)
    return points,combined,weights,wf,statistics,gram,der,pt
def decide(p,w,dim):
    # Scale distance by the full target dimension, including directions outside the basis.
    dot=lambda a,b:(a[:,None]@b).squeeze(1)
    mean=dot(w,p)
    sq=p.square().sum(-1)
    def dist(z):
        return ((sq+z.square().sum(1,keepdim=True)-2.*(p@z[:,:,None]).squeeze(-1)).clamp_min(0)/dim+1.e-10).sqrt()
    med=mean
    old=dist(mean)
    q=old
    for _ in range(24):
        tmp=w/q
        med=dot(tmp/tmp.sum(1,keepdim=True),p)
        q=dist(med)
    gain=((old-q)*w).sum(1)
    assert gain.min()>-5.e-7
    spread=(w*old.square()).sum(1).sqrt()
    return mean,med,gain,spread
def one(spec,day,cols):
    points,cands,mass,free,stats,H,der,pt=spec
    B,R=cols
    n=len(points)
    proj=points@B
    z=cands@B
    t=tick()
    p,q,g,d=decide(z[:,SAMPLES:],free,R.shape[1])
    a1=tick()
    u,v,improve,spread=decide(z,mass,R.shape[1])
    a2=tick()
    jt=der@B/math.sqrt(R.shape[1])
    L=torch.linalg.cholesky(H+torch.eye(4,dtype=H.dtype,device=H.device))
    width=torch.linalg.svdvals(torch.linalg.solve_triangular(L,jt,upper=False))[:,0]
    result=torch.cat([proj,p[:,None],q[:,None],u[:,None],v[:,None]],1)@R+20.
    return result,torch.stack([g,d,improve,spread,width],1),(a1-t,a2-a1)
def bank(home,case,day):
    records=checkroot(home)
    (coords,_),(sens,_),(field,_)=a.read(home/a.ROOT,case,records)
    assert np.max(abs(a.grid().cpu().numpy()-coords))<1.e-10
    A=gpu(sens[:,day,:,:72])
    outputs=[];test=[]
    for m,window in [(day,slice(72,96)),(2,slice(None)),(3,slice(None))]:
        B,R,res=compressor(gpu(field[:,m,:,window,:]),m)
        outputs.append((B,R))
        test.append(res)
    return A,outputs,test
def example(A,noise=.25):
    v=gpu([[.127,-.4,.29,-.35],[-.198,.11,.1,.21]])
    truth=coefficients(v)@A
    _,J=coefficients(v,True)
    d=gpu([[.8,-.9,.7,-.13],[.65,.31,-1.,.054]])
    dr=((coefficients(v+d*1.e-5)-coefficients(v-d*1.e-5))@A)/2.e-5
    assert (dr-(d[:,:,None]*(J@A)).sum(1)).abs().max()<1.e-6
    ns=gpu([noise,noise])
    fit=search(A,truth,ns,4,False)
    assert (fit[0]-v).abs().max()<.001,(fit[0],v)
    state=ways(A,truth,ns)
    assert state[2].sum(1).sub(1.).abs().max()<1.e-9
    return state
def sensors(block,ids):
    ix=[j-1 for j in ids]
    A,R,res=compressor(block[:,:,:,ix],"sensors")
    return A,R,res
def smoke(root,home,i):
    start=tick()
    cc=i%4
    day=i//4
    obs,outs,res=bank(home,cc,day)
    for l,ids in enumerate(LAYOUTS):
        A,R,k=sensors(obs,ids)
        res.append(k)
        st=example(A)
        for b in outs:
            pred,info,_=one(st,day,b)
            assert torch.isfinite(pred).all()and torch.isfinite(info).all()
    print("test",i,res,round(tick()-start,2),flush=True)
    print("end",i,flush=True)
def work(root,home,i):
    start=tick()
    case=i%4
    day=i//4
    obs,outs,res=bank(home,case,day)
    records=calibration(home,day)
    jobs=[]
    for l,ids in enumerate(LAYOUTS):
        A,R,k=sensors(obs,ids)
        res.append(k)
        data=records[ids]
        t=tick()
        rows=[];qa=[];anchors=[];decisions=[]
        first=0.;last=0.;timer=0.
        for j in range(0,len(data),15):
            part=data[j:j+15]
            index,noise,y=zip(*part)
            obs0=gpu(np.stack(y))
            x=obs0@R.T
            t0=tick()
            st=ways(A,x,gpu(noise))
            timer+=tick()-t0
            qa.append(st[4].cpu().numpy())
            anchors.append(st[-1].cpu().numpy())
            allp=[];diag=[]
            for col in outs:
                pred,info,dt=one(st,day,col)
                first+=dt[0]
                last+=dt[1]
                assert torch.isfinite(pred).all()and torch.isfinite(info).all()
                allp.append(pred)
                diag.append(info.cpu().numpy())
            rows.append(torch.cat(allp,-1).cpu().numpy())
            decisions.append(np.stack(diag,1))
            del st
        fields=np.concatenate(rows)
        diag=np.concatenate(decisions)
        info=np.concatenate(qa)
        p=root/f"out{i}_{l}.npz"
        assert fields.shape==(150,len(NAMES),216*216)
        assert diag.shape==(150,3,5)and info.shape==(150,8)
        tag=save(p,pred=fields,diag=diag,qa=info,coeff=np.concatenate(anchors),
                 index=np.asarray([q[0]for q in data],dtype=np.int32))
        jobs.append(dict(slot=i,day=day,case=case,layout=l,sha=tag,file=p.name,rows=len(data),
            seconds=tick()-t,proposal=timer,free_decision=first,mixture_decision=last,
            min_ess=float(info[:,1:3].min()),median_ess=float(np.median(info[:,1:3])),
            min_gain=float(diag[:,:,2].min()),median_gain=float(np.median(diag[:,:,2]))))
        print("saved",i,l,round(tick()-start,2),flush=True)
    ar.put(root/f"log{i}.json",dict(records=jobs,test=res))
    print("end",i,round(tick()-start,2),flush=True)
def summary(root,home):
    rows=[];basis=[]
    for i in range(8):
        cur=ar.get(root/f"log{i}.json")
        rows+=cur["records"]
        basis+=cur["test"]
    assert len(rows)==32
    for r in rows:
        f=root/r["file"]
        assert ar.stamp(f)==r["sha"]
    table(root/"ledger.csv",rows)
    ar.put(root/"sealed.json",dict(atlas=LOCK,pred=ar.stamp(root/"ledger.csv"),methods=NAMES,
         primary=PRIMARY,samples=SAMPLES,bases=basis))
    print("stats",min(r["min_ess"]for r in rows),max(r["seconds"]for r in rows),max(v[1]for v in basis))
    print("locked",ar.stamp(root/"sealed.json"))
    archive(home,root,["ledger.csv","sealed.json"],"pack375_")
if __name__=="__main__":
    root,home,job=Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3]
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    if len(sys.argv)>4 and sys.argv[4]=="smoke":smoke(root,home,int(job))
    else:
        assert root.name==ROOT
        if job=="summary":summary(root,home)
        else:work(root,home,int(job))
