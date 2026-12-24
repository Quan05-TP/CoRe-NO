"""Numerical controls adapted from observatory.h15, same exterior observations.

Keep its 384-point stacked regression, 768-point Nyström KRR, full linear
fit, and tuning grids. For each solver report separately measured fit
and prediction. Never concatenate query rows into a calibration Gram
matrix or fit a scale on query predictions.
"""
from pathlib import Path
import math,time,sys,json
import torch
import numpy as np
from . import material as E
H,I=E.H,E.I
NAMES=("Ridge","Nystrom","FullAKR")


def rms(x):
    return x.square().mean(-1,keepdim=True).clamp_min(1.e-16).sqrt()


def norm(x):
    x=x-x.mean(1,keepdim=True)
    sd=rms(x)
    return x/sd,sd


def rates(plan):
    dist=(plan[:,None]-plan[None,:])
    close=(dist[:,:,2]>0)&(np.abs(dist[:,:,:2]).sum(-1)==0)
    t=np.where(close,dist[:,:,2],np.inf)
    ix=t.argmin(1)
    good=close.any(1)
    D=(np.eye(len(plan))-np.eye(len(plan))[ix])[good]
    return torch.as_tensor(D.T,dtype=torch.float32)


def dct():
    q=torch.arange(4,dtype=torch.float64)
    b=torch.cos(math.pi/4*(q[:,None]+.5)*q[None,:])/math.sqrt(2.)
    b[:,0]/=math.sqrt(2.)
    return torch.kron(b,b).float()


def pooled(groups,n=None):
    size=min(map(lambda t: len(t[0]),groups))
    if n is not None:size=min(size,n//len(groups))
    pts=[]
    for x,y in groups:
        idx=torch.linspace(0,len(y)-1,size,device=x.device).round().long()
        pts.append((x[idx],y[idx]))
    return tuple(torch.cat(a)for a in zip(*pts))


def kernel(x,anchors,gamma):
    d=x.square().sum(1,keepdim=True)+anchors.square().sum(1)[None]-2*x@anchors.T
    return torch.exp((-gamma/150.)*d.clamp_min(0.))


def best(pred,truth):
    err=rms(pred-truth[None]).mean((1,2))
    return int(err.argmin())


def gram(inputs):
    t=None
    for x,y in inputs:
        for a,b in zip(x.split(65536),y.split(65536)):
            z,s=norm(a)
            q=torch.cat([z,b/s],1).double()
            g=q.T@q/len(x)
            t=g if t is None else t+g
    return t/len(inputs)


def ridge(train,val,mode):
    g=gram(train)
    a,b=pooled(val,8192)
    v,s=norm(a)
    maps=[]
    for reg in (.00001,.0001,.001,.01,.1,1.,10.):
        eye=torch.eye(75,device=v.device,dtype=g.dtype)
        maps.append(torch.linalg.solve(g[:75,:75]+reg*eye,g[:75,75:]).float())
    w=torch.stack(maps)
    W=w[best((v@w)*s,b)]
    def call(x):
        q,t=norm(x)
        return q@W*t
    return call


def nystrom(train,val,mode,landmarks=768,chunk=4096):
    a,b=pooled(val,8192)
    v,s=norm(a)
    anchors=norm(pooled(train,landmarks)[0])[0]
    specs=[]
    answers=[]
    for r in (.16,.55,1.6,4.):
        weight=kernel(anchors,anchors,r).double()
        ev,V=torch.linalg.eigh((weight+weight.T)*.5)
        m=(V/ev.clamp_min(.0001).sqrt()).float()
        g=None
        def feature(x,r=r,m=m):
            return torch.cat([x,kernel(x,anchors,r)@m,torch.ones_like(x[:,:1])],1)
        for u,y in train:
            for i in range(0,len(u),chunk):
                z,h=norm(u[i:i+chunk])
                X=torch.cat([feature(z),y[i:i+chunk]/h],1)
                p=(X.T@X).double()*((1.e6/len(train))/len(u))
                g=p if g is None else g+p
        K=g[:-16,:-16]
        B=g[:-16,-16:]
        eye=torch.eye(K.size(0),device=v.device,dtype=K.dtype)
        scale=torch.ones_like(eye.diagonal())
        scale[:75]=75.
        eye=eye*scale
        w=torch.stack([torch.linalg.solve(K+e*eye,B).float()for e in (.01,.1,1.,10.,100.,1000.)])
        specs.append(feature(v)@w*s)
        answers.extend([(feature,q)for q in w])
    feat,W=answers[best(torch.cat(specs),b)]
    def call(x):
        q,t=norm(x)
        return feat(q)@W*t
    return call


def dictionaries(name,device):
    change=rates(I.sites()[I.arrays()[name]]).to(device)
    identity=torch.eye(75,device=device)
    return [identity,change,identity[:,:16],identity[:,16:],
            torch.cat([identity,change],1)]


def mix(choices,y):
    # Convex combination by DCT frequency and by global error. Mirror
    # descent with a small entropy penalty, smoothed RMSE objective.
    base=choices-y
    n,k,d=base.shape
    w=base.new_full((n,d),1/n)
    scale=rms(y).mean()
    for i in range(220):
        diff=(w[:,None]*base).sum(0)
        grad=(base*(diff/(rms(diff)+.01*scale))).mean(1)/scale
        grad=.5*grad+.5*grad.mean(1,keepdim=True)
        w=(.996*w.clamp_min(1.e-16).log()-grad*6.).softmax(0)
    return w


def stack(train,val,mode,m=384,chunk=8192):
    a,b=pooled(val,9216)
    u=dct().to(a.device)
    v,s=norm(a)
    points=norm(pooled(train,m)[0])[0]
    options=[]
    solutions=[]
    for matrix in dictionaries(mode,a.device):
        def view(z,matrix=matrix):
            d=z@matrix
            return d/(rms(d)+.025)*(75/d.size(1))**.5
        ref=view(points)
        for width in (.3,1.2,4.5):
            def feature(z,view=view,ref=ref,width=width):
                w=view(z)
                return torch.cat([z,w,kernel(w,ref,width),torch.ones_like(z[:,:1])],1)
            g=None
            for z,y in train:
                for k in range(0,len(z),chunk):
                    p,den=norm(z[k:k+chunk])
                    zz=torch.cat((feature(p),y[k:k+chunk]@u/den),1)
                    cross=(zz.T@zz).double()*(1.e6/len(train)/len(z))
                    g=cross if g is None else g+cross
            K=g[:-16,:-16]
            B=g[:-16,-16:]
            D=torch.eye(len(K),device=v.device,dtype=K.dtype)
            D[:len(K)-len(ref)-1]*=75.
            sol=torch.stack([torch.linalg.solve(K+w*D,B).float()for w in (.06,3.,150.,3000.)])
            options.append(feature(v)@sol)
            solutions.append((feature,sol))
    def combine(options):
        a=torch.cat(options)
        return torch.cat([a,torch.zeros_like(a[:1])],0)
    w=mix(combine(options)*s,b@u)
    def call(x):
        q,t=norm(x)
        out=combine([f(q)@coef for f,coef in solutions])
        return (out*t*w[:,None]).sum(0)@u.T
    return call


def prepare(home,mode,device):
    stamp={}
    data=[]
    a,b,h=E.cal(home,mode)
    stamp["cal"]=h
    t=torch.as_tensor(I.CORE.copy(),device=device)
    for k in I.FAMILIES:
        z,h=E.L.draw(home,"study",k,mode,device,True)
        q=z.view(-1,235)
        stamp[k]=[list(z.shape),h]
        data.append((q[:,:75].contiguous(),q[:,75:].index_select(1,t)))
        del z,q
    val=list(zip(torch.as_tensor(a,device=device).chunk(3),
        torch.as_tensor(b,device=device).index_select(1,t).chunk(3)))
    stamp["positions"]=I.tag(I.arrays()[mode])
    return data,val,stamp


def timestamp(device):
    if device!="cpu":
        torch.cuda.synchronize()
    return time.monotonic()


@torch.no_grad()
def run(home,mode,arm,x,dest,code,device="cuda"):
    assert mode in H.MODES and arm in NAMES
    f=dest/(mode+"_"+arm+".npz")
    if not f.exists():
        t=timestamp(device)
        data,val,source=prepare(home,mode,device)
        test=torch.as_tensor(x,device=device)
        t0=timestamp(device)
        fn=(ridge,nystrom,stack)[NAMES.index(arm)](data,val,mode)
        t1=timestamp(device)
        y=torch.cat([fn(v)for v in test.split(4096)])
        t2=timestamp(device)
        check=fn(test[:137].flip(0).contiguous()).flip(0)
        torch.testing.assert_close(check,y[:137],rtol=5.e-4,atol=2.e-5)
        assert torch.isfinite(y).all()
        H.dump(f,mode=mode,arm=arm,code=code,input=I.tag(x),output=y.cpu().numpy(),
               setup=t0-t,training=t1-t0,seconds=t2-t1,source=json.dumps(source,sort_keys=True))
    with np.load(f,allow_pickle=False)as z:
        assert (str(z["input"])==I.tag(x)and str(z["mode"])==mode and str(z["arm"])==arm
                and str(z["code"])==code and z["output"].shape==(len(x),16)
                and np.isfinite(z["output"]).all())
        print("classical",mode,arm,H.checksum(f),float(z["training"]),float(z["seconds"]),flush=True)


def test():
    from observatory.h15 import pack,kernels,stack as old
    torch.set_num_threads(1)
    torch.manual_seed(235)
    for m in H.MODES:
        name="H25_"+m
        pack.plans.MENU[name]=I.sites()[I.arrays()[m]]
        def sample(n):
            a=torch.randn(n,75)*.05
            return (a,.01*torch.randn(n,16)+.1*a[:,:16])
        data=[sample(527+k)for k in range(3)]
        val=[sample(173)for _ in range(3)]
        x,y=sample(103)
        for j,method in enumerate((ridge,nystrom,stack)):
            t=time.monotonic()
            fn=method(data,val,m)
            if method==stack:
                # H15 evaluates calibration and query in one matmul.
                # Evaluate the original fit with an empty query so that
                # changing test batch size can never perturb its stack.
                v,_,truth,u=old.bank(name,data,val,x[:0])
                a=old.bank(name,data,val,x)[1]
                r=(a*old.mix(v,truth)[:,None]).sum(0)@u.T
            else:
                r=(kernels.ridge,kernels.nystrom)[j](data,val,x)
            p=fn(x)
            assert p.shape==r.shape
            torch.testing.assert_close(p,r,rtol=.001,atol=1.e-6)
            torch.testing.assert_close(fn(x.flip(0)).flip(0),p,rtol=.001,atol=1.e-6)
            print(m,NAMES[j],float((p-r).abs().max()),time.monotonic()-t,flush=True)


if __name__=="__main__":
    test()
