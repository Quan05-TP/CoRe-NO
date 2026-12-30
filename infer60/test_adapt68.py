"""Only synthetic and public layout tests. No trajectory values or files."""
import sys
import numpy as np
import torch
from reach53.budget import configure
from reach53.aperture import design
from . import adapt68 as a,bank68 as b,history67 as h,moments68 as m
from .grid68 import source_book,plans


def refcheck(x,y,plan,model):
    """Compare PRESS with independent refits, using only the kept samples."""
    n,rows=len(x),np.arange(len(x))
    unit,feat=h.units(x,plan)
    grams=h.grams(feat,feat)
    compare=lambda z,d:np.testing.assert_allclose(z.cpu().numpy(),d,rtol=5.e-8,atol=5.e-8)
    compare(model.gram[0],grams)
    folds=dict(Time=rows.reshape(4,-1))
    if n==32:folds["Side"]=rows.reshape(4,2,4).transpose(1,0,2).reshape(2,16)
    for name,tests in folds.items():
        coef=np.zeros((h.N,n,n))
        for test in tests:
            keep=np.setdiff1d(rows,test)
            for j,(k,lam)in enumerate(h.INDEX):
                gram=grams[h.KERNEL.index(k)]
                system=gram[np.ix_(keep,keep)]+lam*np.eye(len(keep))
                cross=gram[np.ix_(keep,test)]
                coef[j][np.ix_(test,keep)]=np.linalg.solve(system,cross).T
            coef[-2,test]=h.neighbors(grams[3,test],keep)
            coef[-1,test]=h.projection(grams[2],grams[2,test],keep)
            assert not np.any(coef[:,test][:,:,test])
        compare(model.cv[name][0],coef)
        est=(coef@(y/unit)).transpose(1,0,2)*unit[:,None]
        v=model.use(torch.as_tensor(y[None],device=model.x.device))[0][name]
        compare(v[0],est)


def guardcheck(s,n,y,x,model):
    # Independent 9-point evaluation in the original spatial norm.
    h0={"Time":s(n,32,16),"Side":s(n,32,16)}
    h0["Time"][1]=y[1]
    h0["Side"][1]=y[1]
    factor,value,_,_=a.guard(h0,y,model)
    score=[]
    for j in range(9):
        r=j/8.
        vals=[]
        for z in h0.values():
            baseline=a.size(a.center(y-model))
            loss=a.size(a.center(y-(model+r*(z-model))))
            vals.append(baseline-loss)
        time=vals[0].reshape(n,4,8).mean(2)
        side=vals[1].reshape(n,4,2,4).mean((1,3))
        worst=torch.minimum(time.amin(1),side.amin(1))
        avg=torch.stack(vals).mean((0,2))
        rate=a.size(a.center(y)).mean(1).clamp_min(b.TINY)
        score.append((.82*avg+.18*worst)/rate-.002*r*r)
    curve=torch.stack(score,1)
    expect,idx=curve.max(1,True)
    torch.testing.assert_close(value,expect,rtol=1.e-7,atol=5.e-8)
    torch.testing.assert_close(factor,idx.double()/8.)
    assert (value>=-1.e-12).all() and float(factor[1])==1.
    # Wrong transfer direction for every calibration point means zero step.
    poor=dict.fromkeys(h0,model-(y-model))
    assert not a.guard(poor,y,model)[0].any()
    for k in (27,75):
        q=x[:,:3,:k]
        v=x[:,:,:k]
        cover,mag,d=a.shift(v,q)
        assert (cover==1.).all()and (mag==1.).all()
        others=a.shift(-v,-q)
        torch.testing.assert_close(others[0],cover)
        torch.testing.assert_close(others[1],mag)
        assert (a.shift(v,1.e5*q)[1]<.01).all()
    print("verified grid loss, refusal, shape and physical scale checks",flush=True)


def check(device):
    configure()
    torch.manual_seed(827624)
    def rand(*s):return torch.randn(*s,device=device,dtype=torch.double)
    def cpu(v):return v.detach().cpu().numpy()
    n=3
    x=rand(n,32,75)
    y=rand(n,32,16)
    q=rand(n,5,75)
    model=.72*y+rand(n,32,16)
    new=rand(n,5,16)
    z=design(14)[2]
    bank=a.Bank(x,z)
    refcheck(cpu(x[0]),cpu(y[0]),z,bank)
    inner=a.Bank(x[:,:16],z,geometry=False)
    refcheck(cpu(x[0,:16]),cpu(y[0,:16]),z,inner)
    guardcheck(rand,n,y,x,model)
    pred,aux=a.evaluate(bank,q,y,model,new)
    assert all(torch.isfinite(e).all() for e in [*pred.values(),aux])
    assert aux.shape==(n,5,len(a.EVIDENCE))
    for k in ("Screened","Unscreened","NoShift","NoTransferCheck","OnlyCheck"):
        torch.testing.assert_close(pred[k].mean(-1),new.mean(-1))
    # Splitting the batch or a query cannot change any learned fit.
    singleton,aux1=a.evaluate(a.Bank(x[:1],z),q[:1,:1],y[:1],model[:1],new[:1,:1])
    for key,u in singleton.items():
        torch.testing.assert_close(u,pred[key][:1,:1],atol=1.e-7,rtol=1.e-7)
    torch.testing.assert_close(aux1,aux[:1,:1],rtol=1.e-7,atol=1.e-7)
    # Nonoverlap is a statement about raw space/time addresses.
    for p,g in plans():
        union,xx,yy=source_book(p,g)
        offsets=np.hstack((xx.reshape(32,-1),yy.reshape(32,-1)))
        side=np.arange(32)%8<4
        assert not set(offsets[side].flat)&set(offsets[~side].flat)
        for i in range(4):
            time=np.arange(32)//8==i
            assert not set(offsets[time].flat)&set(offsets[~time].flat)
    print("verified all blocked refits, outer exclusion and batch independence",flush=True)
    v=rand(n,32,6,75)
    v[:,:,:,:27]=x[:,:,None,:27]
    t=rand(n,32,6,16)
    a0,cost=a.crossfit(z,v[:,:,2],y,t[:,:,2])
    assert (a0>=0).all()and (cost>=0).all()
    for row in (0,7):
        altered=y.clone()
        altered[:,row]+=rand(n,16)*1.e4
        z0,_=a.crossfit(z,v[:,:,2],altered,t[:,:,2])
        idx=[i for i in range(32)if (i%8)//4==(row%8)//4 and i!=row]
        torch.testing.assert_close(z0[:,idx],a0[:,idx])
    p=q[:,:,:27]
    prior=rand(n,p.size(1),6)
    order=a.decide(v,y,t,p,design(14),prior)
    test=a.decide(v[:2],y[:2],t[:2],p[:2,:1],design(14),prior[:2,:1])
    for u,w in zip(order,test):torch.testing.assert_close(u[:2,:1],w,atol=1.e-8,rtol=1.e-8)
    assert (order[0][:,:,0]==order[2].argmin(-1)).all()
    assert torch.equal(a.unsplit(a.split_half(v)),v)
    # For the rule returned by the game, the adversarial risk obtained
    # by enumerating the corners must equal the advertised upper bound.
    for g in (4,14):
        for j,plan in enumerate(design(g)):
            mu,cov,w,_=m.condition(v[:,:,j],y,plan,p)
            fit=m.fit(v[:,:,j],y,plan,p)
            lo,cost,A,bias=m.solution(mu,cov,fit["least"],m.K,m.RIDGE)
            torch.testing.assert_close(fit["A"],A)
            torch.testing.assert_close(fit["B"],bias)
            upper=(1.-m.MASS)*(w*cost).sum(-1)+m.MASS*cost.amax(-1)
            torch.testing.assert_close(fit["upper"],upper)
            assert (lo<=fit["lower"]+1.e-9).all()and (fit["lower"]<=upper+1.e-9).all()
            assert (fit["nominal"]<=fit["plain"]+1.e-9).all()
            z=m.predict(fit,q,plan)
            # Reversing the sign leaves uncertainty unchanged.
            inv=m.fit(-v[:,:,j],-y,plan,-p)
            for k in ("nominal","upper","lower","null"):
                torch.testing.assert_close(fit[k],inv[k])
            for out,d in zip(z,m.predict(inv,-q,plan)):torch.testing.assert_close(out,-d)
    print("nested decisions and least-favorable conditional law verified",flush=True)
    v.zero_()
    y.zero_()
    t.zero_()
    bank=a.Bank(v[:,:,0],design(4)[0])
    pred,aux=a.evaluate(bank,q,y,t[:,:,0],new)
    assert all(torch.isfinite(e).all()for e in [*pred.values(),aux])
    torch.testing.assert_close(pred[a.PRIMARY],new)
    zero=a.decide(v,y,t,p,design(4),prior*0.)
    assert all(not e.any()for e in zero)
    print("zero-support fallback passed",flush=True)


if __name__=="__main__":check(sys.argv[1]if len(sys.argv)>1 else "cpu")
