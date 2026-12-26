"""Pure NumPy metrics computed on the storage host after commitment."""
import numpy as np
from resolve31 import propagation as P


def rms(x):
    return np.sqrt(np.square(np.ascontiguousarray(x,dtype=np.float64)).mean(axis=-1))


def ratio(a,b):
    return np.divide(a,b,out=np.full(np.broadcast(a,b).shape,np.nan),where=b!=0.)


def auc(score,event):
    # Mann-Whitney rank with exact half credit for ties.
    if not event.any()or event.all():return np.nan
    values,indices,counts=np.unique(score,return_inverse=True,return_counts=True)
    wins=np.bincount(indices.reshape(-1),weights=event,minlength=len(values))
    loss=counts-wins
    return float(wins@(loss.cumsum()-.5*loss))/(wins.sum()*loss.sum())


def upper(score):
    # Fractional ties at exactly 50% retained weight. No outcome-dependent
    # tiebreaking, including in the zero-action mass.
    at=np.partition(score,len(score)//2)[len(score)//2]
    hi=score>at
    eq=score==at
    return hi.astype(float)+eq*((len(score)*.5-hi.sum())/eq.sum())


CAL=("n","active","win","prob","brier","auc","hold","error","retainedHold",
     "retainedError","retainedWin","retainedProb","ece","improve","harm","unchanged")


def calibration(prob,err,base,active):
    n=len(base)
    if n==0:return [0]+[np.nan]*(len(CAL)-1)
    w=upper(prob)
    hit=err<base
    # Calibration-in-the-large and ten equal-width bins, including 1.
    j=np.clip((prob*10).astype(int),0,9)
    ece=np.abs(np.bincount(j,weights=prob-hit)).sum()/n
    d=base-err
    return [n,active.mean(),hit.mean(),prob.mean(),np.square(prob-hit).mean(),auc(prob,hit),
            base.mean(),err.mean(),w@base/(.5*n),w@err/(.5*n),w@hit/(.5*n),w@prob/(.5*n),
            ece,np.maximum(d,0.).mean(),np.maximum(-d,0.).mean(),(err==base).mean()]


SOURCE={"Combined":("Confidence",0),"Caution":("Confidence",1),"Select":("Confidence",2),
        "Supported":("Certificate",4),"Margin":("Scale",4),"Hard":("Scale",13),"Full":("Evidence",0),
        "Robust":("Evidence",11),"Verify":("Evidence",7),"Fit":("Posterior",0)}


def compare(block,decision,y,sl):
    k,j=SOURCE[decision]
    p=block["Full"if decision=="Fit"else decision][sl]
    score=block[k][sl,j]
    assert np.min(score)>=-1.e-8 and np.max(score)<=1.+1.e-8
    active=np.any(p!=0.,axis=1)
    err=rms(p-y[sl])
    base=rms(y[sl])
    assert np.array_equal(base[~active],err[~active])
    return [calibration(score,err,base,active),
            calibration(score[active],err[active],base[active],active[active])]


FREQUENCY=("hold","rmse","true1","forecast1","dot1","phaseSum","phaseSupport",
           "relativeSum","relativeSupport","turn","predTurn","dotTurn",
           "true0","forecast0","dot0","true2","forecast2","dot2","direct1","direct0","direct2")


def moments(truth,p):
    def residual(x):
        a,b,c,d=(x[:,i]for i in range(4))
        return .5*(a+b+c+d),.5*(a-b+c-d)
    t,z=truth
    u,w=P.feature(p)
    x0,x2=residual(t)
    y0,y2=residual(u)
    def cross(a,b):return (a*b).sum(axis=(1,2))
    def pair(a,b):return [cross(a,a),cross(b,b),cross(a,b)]
    terms=pair(x0,y0)+pair(x2,y2)+[np.square(np.abs(z-w)).sum((1,2)),
                      cross(x0-y0,x0-y0),cross(x2-y2,x2-y2)]
    arr=np.concatenate((P.measured(truth,p),np.stack(terms,-1)),axis=2)
    # Four real increments: two real modes and one conjugate pair.
    np.testing.assert_allclose((2.*arr[:,:,18]+arr[:,:,19]+arr[:,:,20])/32.,
                               arr[:,:,1]**2,rtol=3.e-10,atol=1.e-30)
    return arr


def frequency(a):
    mean=dict(zip(FREQUENCY,a))
    v=P.report(a[:12])
    # No phase at zero support. If predictions have zero magnitude but
    # support exists in the truth, the truth-weighted score earns zero.
    for key,weight in [("absolute","phaseSupport"),("relative","relativeSupport")]:
        if mean[weight]==0.:v[key]=np.nan
    if mean["turn"]==0. or mean["predTurn"]==0.:v["quadrature"]=np.nan
    if mean["true1"]==0. or mean["forecast1"]==0.:v["coherence"]=np.nan
    v["skill"]=100.*(1.-float(ratio(a[1],a[0])))
    for j,c in enumerate(("dc","fundamental","nyquist")):
        factor=2. if j==1 else 1.
        ref=mean["true"+str(j)]
        err=mean["direct"+str(j)]
        v[c+"Rms"]=np.sqrt(err*factor/32.)
        v[c+"Hold"]=np.sqrt(ref*factor/32.)
        v[c+"Skill"]=100.*(1.-np.sqrt(ratio(err,ref)))
    return v


BANDS=("mean","row","column","interaction")
DETAIL=("base","error","forecast","support","direction","active","positive","oracle",
        "positiveOracle","cost","gain","negative","noSignal")


def scales(f):
    q=f.reshape(-1,4,4)
    m=q.mean((1,2),keepdims=True)
    x=q.mean(2,keepdims=True)
    y=q.mean(1,keepdims=True)
    return np.stack((np.broadcast_to(m,q.shape),np.broadcast_to(x-m,q.shape),
                     np.broadcast_to(y-m,q.shape),q-x-y+m),axis=1).reshape(-1,4,16)


def projection(y,p):
    # Diagnose alignment/scale failures without crediting an oracle as
    # a predictor. fit and posfit use individual withheld outcomes.
    t=scales(y)
    q=scales(p)
    h,m=rms(t),rms(q)
    v=(q*t).mean(2)
    active=m>0.
    ok=active&(h>0.)
    cos=np.divide(v,h*m,out=np.zeros_like(v),where=ok).clip(-1.,1.)
    fit=h*np.sqrt(np.maximum(0.,1.-cos**2))
    posfit=h*np.sqrt(np.maximum(0.,1.-np.maximum(0.,cos)**2))
    e=rms(q-t)
    return np.stack((h,e,m,ok,cos,active,v>0.,fit,posfit,np.maximum(0.,e-h),
                     np.maximum(0.,h-e),v<0.,h==0.),axis=-1)


REGIONS=("abstain","low","middle","high","highest")
GATE=("n","active","forecastWin","win","proxy","radius","near","ess","hold",
      "error","unfiltered","rescue","lost","regret","negativeBand","smallResponse")
FAMILIES=("Level","Change","Packet","Moving")
SOURCE_DIAG=("n","criterion","fit","evidence","prefixBase","prefixError","prefixSuccess",
             "hold","raw","alternative","skillEvent","mismatch","reversed","spread","agree")
SUBSETS=("all","lowerHalf","upperHalf")


def gate(d,y,sl):
    v=d["Certificate"][sl]
    a=d["Supported"][sl]
    z=rms(y[sl])
    e=rms(y[sl]-a)
    f=rms(y[sl]-d["Full"][sl])
    used=np.any(a!=0.,axis=1)
    idx=np.where(used,1+np.searchsorted([.005,.025,.075],v[:,7],side="right"),0)
    size=rms(a)
    features=np.stack((np.ones(len(e)),used,v[:,4],e<z,v[:,7],v[:,8],v[:,9],v[:,10],
                       z,e,f,(f>=z)&(e<z),(f<z)&(e>=z),e-np.minimum(z,f),
                       (v[:,:4]<0.).any(1),size<=.05*z),1)
    out=np.zeros((len(REGIONS),len(GATE)))
    np.add.at(out,idx,features)
    assert out[:,0].sum()==len(e)
    return out


def mechanisms(d,y,sl):
    # Equal mass halves by external predictability or fitted exterior
    # power, with fractional weight on ties and no use of hidden answers.
    result=[]
    z=rms(y[sl])
    for j,k in enumerate(FAMILIES):
        if j<2:
            p,t=np.split(d["Reveal"][sl,16*j:16*(j+1)],2,axis=1)
            h=d["Checks"][sl,18*j:18*(j+1)]
            f=k+"First"
            counter=k+"Old"
            base=rms(t)
            err=rms(p-t)
            criterion=-h[:,6]/np.maximum(h[:,7],.01)
            fit=h[:,13]
            evidence=h[:,12]
            spread=h[:,8]
            agree=h[:,14]
        else:
            h=d["Fit"][sl,9*(j-2):9*(j-1)]
            f,counter=("Grid","Backward")if j==2 else ("SteadyGrid","Counter")
            base=1.-h[:,0]
            err=1.-h[:,1]
            fit=h[:,0]
            criterion=h[:,1]
            evidence=h[:,2]
            spread=h[:,3]
            agree=h[:,7]
        error=rms(d[k][sl]-y[sl])
        first=rms(d[f][sl]-y[sl])
        reverse=rms(d[counter][sl]-y[sl])
        outside=err<base
        features=np.stack((np.ones(len(z)),criterion,fit,evidence,base,err,outside,
            z,error,first,error<z,outside&(error>=z),reverse,spread,agree),1)
        hi=upper(criterion)
        arr=np.stack((np.ones_like(hi),1.-hi,hi))@features
        np.testing.assert_allclose(arr[1:,:1].sum(),len(z))
        result.append(arr)
    return np.stack(result)


def test():
    assert P.check()
    rng=np.random.default_rng(352342)
    for n in (1,2,33,60):
        score=rng.integers(0,7,size=n)/6.
        hit=rng.uniform(size=n)>.5
        np.testing.assert_allclose(upper(score).sum(),.5*n)
        if hit.any()and not hit.all():
            m=score[hit,None]-score[None,~hit]
            np.testing.assert_allclose(auc(score,hit),(m>0.).mean()+.5*(m==0.).mean())
        z=rng.normal(size=(n,160))
        y=P.feature(z)
        for p in (z,-z,.5*z,z*0.,np.roll(z,40,axis=1),rng.normal(size=z.shape)):
            f=moments(y,p)
            for a in f.mean(0):
                r=frequency(a)
                np.testing.assert_allclose(sum(r[c+"Rms"]**2 for c in
                      ("dc","fundamental","nyquist")),((2.*a[18]+a[19]+a[20])/32.))
            a=projection(z[:,:16],p[:,:16])
            np.testing.assert_allclose((a[:,:,1]**2).sum(1),rms((z-p)[:,:16])**2)
    black=np.zeros((2,160))
    r=frequency(moments(P.feature(black),black)[0,1])
    assert np.isnan([r[k]for k in ("absolute","relative","skill","quadrature")]).all()
    return True
