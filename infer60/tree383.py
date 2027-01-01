"""Post-score full-domain marginal integration. Preserve unrefined cells and their evidence. No optimization of a method on outcomes."""
import sys,math
from pathlib import Path
import numpy as np
import torch
from . import thermal375 as t,heat372 as h,boot377 as b,score376 as s
from .mesh303 import tick
from .registry import ar,table,save
from .report69 import archive
ROOT="tree383a"
gpu=h.gpu
# Common abscissae in log materials, then refine top cells by splitting each side in thirds.
ORDERS=((128,3072,3,20,16384),(240,8192,4,32,32768))
def cdf(x):return .5*torch.erfc(-x/math.sqrt(2.))
def gauss(n):
    x,w=np.polynomial.legendre.leggauss(n)
    return gpu((x+1.)*.5),gpu(w*.5)
def band(mu,std,bound):
    # Integrate in the smaller tail, reflecting negative endpoints in the other tail.
    sign=torch.where(mu>=0,1.,-1.)
    a=cdf((-bound-mu.abs())/std)
    p=(cdf((bound-mu.abs())/std)-a).clamp_min(1.e-300)
    return sign,a,p
def inv(mu,std,sign,a,p,u):
    z=torch.special.ndtri((a+p*u).clamp(1.e-299,1.-1.e-15))
    return mu+std*sign*z
def moments(Y,sigma,F,free,n):
    # Normal posterior on standardized nuisance parameters before truncation.
    u=(F[...,0,:]-Y[:,None,:])/sigma[:,None,None]
    g=5.*F[...,1,:]/sigma[:,None,None]
    H=(g*g).sum(-1)+1.
    r=-(u*g).sum(-1)
    var=H.reciprocal()
    m=r*var
    S=var.sqrt()
    normal=math.erf(2./math.sqrt(2.))
    if free:
        v=.20*F[...,2,:]/sigma[:,None,None]
        k=(v*g).sum(-1)
        h2=1.+v.square().sum(-1)-k.square()*var
        arhs=-(u*v).sum(-1)-k*m
        sm=h2.rsqrt()
        am=arhs/h2
        bshift=-k*var
        # p(b | a,y), followed by the remaining one-dimensional integral over a.
        xs,weights=gauss(n)
        sign,begin,prob=band(am,sm,2.5)
        ab=inv(am[...,None],sm[...,None],sign[...,None],begin[...,None],prob[...,None],xs)
        _,_,corr=band(m[...,None]+bshift[...,None]*ab,S[...,None],2.)
        mass=prob*((corr*weights).sum(-1))
        log=-.5*(u.square().sum(-1)-m*r-am*arhs+H.log()+h2.log())+mass.clamp_min(1.e-300).log()
        log-=math.log(normal*math.erf(2.5/math.sqrt(2.)))
    else:
        _,_,mass=band(m,S,2.)
        log=-.5*(u.square().sum(-1)-m*r+H.log())+mass.log()-math.log(normal)
        bshift=am=sm=torch.zeros_like(m)
    return log,torch.stack([m,S,am,sm,bshift],-1)
def integrate(A,Y,sigma,free,mode):
    N,K,L,n,T=ORDERS[mode]
    nrow=len(Y)
    x=(gpu(range(N))+.5)*(2./N)-1.
    centers=torch.stack(torch.meshgrid(x,x,indexing="ij"),-1).reshape(-1,2)
    step=2./N
    d=gpu([-1.,0.,1.])
    off=torch.stack(torch.meshgrid(d,d,indexing="ij"),-1).reshape(1,1,9,2)
    points=centers[None].expand(nrow,-1,-1)
    hst=[]
    stored=[]
    area=torch.ones_like(sigma)*0.
    linear=A.reshape(3,t.M,-1).permute(1,0,2).contiguous()
    for lev in range(L+1):
        if lev==0:
            F=(t.a.interp(centers)@linear.flatten(1)).reshape(1,-1,3,A.shape[-1])
        else:
            F=(t.a.interp(points.reshape(-1,2))@linear.flatten(1)).reshape(nrow,-1,3,A.shape[-1])
        log,par=moments(Y,sigma,F,free,n)
        log=log+2.*math.log(step/2.)
        z=log.logsumexp(1)
        for law,_,_ in stored:z=torch.logaddexp(z,law.logsumexp(1))
        hst.append(z)
        if lev==L:
            area+=log.shape[1]*(step/2.)**2
            stored.append((log,points,par))
            break
        choice,ix=log.topk(K,1)
        mask=torch.ones_like(log,dtype=torch.bool)
        mask.scatter_(1,ix,False)
        tail=log.masked_fill(~mask,-torch.inf)
        area+=(log.shape[1]-K)*(step/2.)**2
        stored.append((tail,points,par))
        cr=points.gather(1,ix[...,None].expand(-1,-1,2))
        step/=3
        points=(cr[:,:,None,:]+off*step).reshape(nrow,-1,2)
    assert torch.isfinite(z).all()and (area-1.).abs().max()<1.e-12
    log,points,par=[torch.cat(layers,1)for layers in zip(*stored)]
    assert torch.max((log.logsumexp(1)-z).abs())<1.e-8
    assert points.abs().max()<=1.
    retain=area
    # Use stratified points in the ordered cell CDF, with scrambled Sobol points conditional on a cell.
    prob=log.softmax(1)
    ess=prob.square().sum(1).reciprocal()
    c=prob.cumsum(1).contiguous()
    c[:,-1]=1.
    q=torch.quasirandom.SobolEngine(3,scramble=True,seed=71137+int(free)+mode*337).draw(T,dtype=torch.float64).cuda()
    ids=torch.searchsorted(c,q[None,:,0].expand(nrow,T).contiguous()).clamp_max(c.shape[-1]-1)
    point=points.gather(1,ids[...,None].expand(-1,-1,2))
    pars=par.gather(1,ids[...,None].expand(-1,-1,5))
    m,S,am,sm,d=pars.unbind(-1)
    if free:
        a=inv(am,sm,*band(am,sm,2.5),q[:,1]).clamp(-2.5,2.5)
        m=m+d*a
    else:a=torch.zeros_like(m)
    sign,base,p=band(m,S,2.)
    b0=inv(m,S,sign,base,p,q[:,2]).clamp(-2.,2.)
    wt=p/p.sum(1,keepdim=True)if free else torch.ones_like(p)/T
    # Within a cell, reweight by p(b in bounds | a) divided by its expectation there.
    if free:
        # The cell probabilities already include this term. Remove its marginal to avoid double counting.
        gl,wt0=gauss(n)
        xx=pars[...,0]
        ss,aa,pp=band(am,sm,2.5)
        possible=inv(am[...,None],sm[...,None],ss[...,None],aa[...,None],pp[...,None],gl)
        _,_,normalizer=band(xx[...,None]+d[...,None]*possible,S[...,None],2.)
        wt=p/((wt0*normalizer).sum(-1).clamp_min(1.e-300))
        wt/=wt.sum(1,keepdim=True)
    z4=torch.cat([point,b0[...,None],a[...,None]],-1)
    coeff=t.coefficients(z4.flatten(0,1)).reshape(nrow,T,-1)
    vals=torch.stack([z,retain,ess,hst[-1]-hst[-2],1./wt.square().sum(1)],1)
    assert wt.isfinite().all()and coeff.isfinite().all()
    return coeff,wt,vals
def solve(A,Y,sigma,mode,outs):
    fixed,wa,sa=integrate(A,Y,sigma,False,mode)
    free,wf,sf=integrate(A,Y,sigma,True,mode)
    pr=torch.sigmoid(sf[:,0]-sa[:,0])
    combined=torch.cat([fixed,free],1)
    w=torch.cat([(1.-pr[:,None])*wa,pr[:,None]*wf],1)
    vals=[]
    for B,R in outs:
        z=combined@B
        f,r,_,_=t.decide(z[:,wa.shape[1]:],wf,R.shape[-1])
        u,v,_,_=t.decide(z,w,R.shape[-1])
        vals.append(torch.stack([f,r,u,v],1)@R+20.)
    return torch.cat(vals,-1),torch.cat([pr[:,None],sa,sf],1)
def fit(root,home,i):
    b.check(home)
    t0=tick()
    day=i//4
    ids=t.LAYOUTS[i%4]
    A,outs,_=t.bank(home,1,day)
    A,R,_=t.sensors(A,ids)
    raw=t.calibration(home,day)[ids]
    index=np.array([q[0]for q in raw])
    entry=next(q for q in s.ledger(home)if int(q["slot"])==day*4+1 and int(q["layout"])==i%4)
    f=home/t.ROOT/entry["file"]
    assert ar.stamp(f)==entry["sha"]
    with np.load(f,allow_pickle=False)as z:
        assert np.array_equal(z["index"],index)
        orig=gpu(z["pred"])
        q0=z["qa"][:,0]
        coeff=gpu(z["coeff"])
    tests=[];prev=orig[:,5:];times=[];predictions=[]
    # All decisions before the diagnostic scorer reads labels.
    for mode in range(2):
        start=tick();parts=[];qa=[]
        for j in range(0,len(raw),5):
            ix,sigma,x=zip(*raw[j:j+5])
            pred,diag=solve(A,gpu(np.stack(x))@R.T,gpu(sigma),mode,outs)
            parts.append(pred);qa.append(diag)
        pp=torch.cat(parts)
        q=torch.cat(qa)
        drift=(pp-prev).square().mean(-1).sqrt()
        times.append(tick()-start)
        aa=[]
        # Re-obtain the fixed-source regularized optimum, as the archived Pick may contain the free optimum.
        use=gpu(np.stack([r[2]for r in raw]))@R.T
        tight=t.search(A,use,gpu([r[1]for r in raw]),3,True)[0]
        point=torch.where(q[:,:1]>.5,coeff[:,3,:],tight)
        C=t.coefficients(point)
        for B,D in outs:aa.append((C@B)@D+20.)
        pred=torch.cat([orig[:,:4],torch.cat(aa,-1)[:,None],pp],1)
        predictions.append(pred)
        tests.append(torch.cat([q,drift],1))
        prev=pp
        print("direct",i,mode,round(tick()-t0,1),float(q[:,0].mean()),float(drift[:,-1].mean()),flush=True)
    raw=s.trials(home)
    _,y,keys=s.targets(home)
    full=[]
    for j in index:
        v=raw[j]
        key=(v["regime"],float(v["imposed_offset_K"]))
        full.append(np.concatenate([y[keys[key+(h.DATES[day],)],73:],*[y[keys[key+(d,)],1:]for d in h.DATES[2:]]]))
    target=gpu(np.stack(full))
    err=torch.stack([s.measure(p.reshape(len(index),len(t.NAMES),216,216),target)for p in predictions],1)
    assert torch.isfinite(err).all()
    p=root/f"unit{i}.npz"
    tag=save(p,index=index,err=err.cpu().numpy(),diag=torch.stack(tests,1).cpu().numpy(),p0=q0)
    ar.put(root/f"r{i}.json",dict(sha=tag,slot=i,times=times))
    print("end",i,round(tick()-t0,1),flush=True)
def summary(root,home):
    batches=[];timings=[]
    for i in range(8):
        p=root/f"unit{i}.npz"
        info=ar.get(root/f"r{i}.json")
        assert ar.stamp(p)==info["sha"]
        with np.load(p,allow_pickle=False)as g:batches.append({k:g[k]for k in g.files})
        timings.append(info)
    fields={k:np.concatenate([v[k]for v in batches])for k in batches[0]}
    ids=np.argsort(fields["index"])
    assert np.array_equal(fields["index"][ids],np.arange(1200))
    X,Q,P=[fields[k][ids]for k in ("err","diag","p0")]
    idx=s.groups(s.trials(home))
    rows=[];paired=[]
    for mode in range(2):
        pair=b.paired(X[:,mode],t.NAMES,t.PRIMARY,idx,1)
        paired.extend(dict(order=mode,**r)for r in pair if r["metric"]=="field")
        for grp,mask,_,_ in b.blocks(idx):
            q=Q[mask,mode]
            src=q[:,0]
            pf=P[mask]if mode==0 else Q[mask,0,0]
            ess=np.where(src>.5,q[:,8],q[:,3])
            evidence=q[:,[4,9]]
            d=q[:,-1]
            row=dict(order=mode,group=grp,n=len(q),mass=src.mean(),change=abs(src-pf).mean(),
                max_mass_change=abs(src-pf).max(),p95_mass_change=np.quantile(abs(src-pf),.95),drift=d.mean(),p95=np.quantile(d,.95),maximum=d.max(),min_area=q[:,[2,7]].min(),
                median_nodes=np.median(ess),min_nodes=ess.min(),worst_logstep=abs(evidence).max(),
                low=int((ess<32).sum()),max_qmc_weight_loss=1.-q[:,10].min()/ORDERS[mode][-1])
            row.update(dict(zip(t.NAMES,X[mask,mode,3,:,0].mean(0))))
            rows.append(row)
            if grp=="all":print(mode,[(k,round(float(row[k]),6))for k in ("mass","change","drift","min_area","min_nodes","worst_logstep","Pick","FreeMedian","Mean","Median")])
    files={}
    for name,tab in (("convergence",rows),("paired",paired)):
        p=root/f"{name}.csv"
        table(p,tab)
        files[p.name]=ar.stamp(p)
    ar.put(root/"sealed.json",dict(underlying=b.LOCK,files=files,orders=ORDERS,shards=timings))
    print("locked",ar.stamp(root/"sealed.json"))
    archive(home,root,[*files,"sealed.json"],"pack383_")
if __name__=="__main__":
    root,home,job=Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3]
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    assert root.name==ROOT
    if job=="summary":summary(root,home)
    else:fit(root,home,int(job))
