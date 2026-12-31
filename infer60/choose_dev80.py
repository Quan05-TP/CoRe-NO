"""Paired leave-one-system-out comparison of propagation transfer.

Analytic replay, ridge stacking and covariate-conditioned residual stacking
use comparable information. Every fit is isolated from all validation
labels for the omitted system. One shared predictor for both distances.
"""
from pathlib import Path
import torch,sys,time
from . import design80 as d
from .registry import ar,table
D=torch.double
EPS=1.e-60
ARMS=("Mean","Replay","Nearby","Prior","Stability","Reduced","Side","Stack","Learn","Free","Anchor")
COSTS=(.002,.04,.5)


def rows(root,device):
    bank={}
    for j in range(6):
        for rec in ar.get(root/f"proof{j}.json"):
            data=ar.load(root/(rec["name"]+".npz"),rec["sha"])
            x={k:torch.as_tensor(z,device=device)for k,z in data.items()}
            bank[rec["study"],rec["gap"]]=x
    assert len(bank)==24
    return bank


def features(table):
    # X, metrics and replay risk are objective-independent. All labels
    # remain outside this function. Leading shape [N, action, 16].
    f=table["out"].flatten(0,1).transpose(0,1)
    u=table["scale"].flatten()
    meta=table["context"].flatten(0,1)
    err=table["errors"].flatten(0,1).transpose(0,1)
    gram=table["gram"].flatten(0,1).transpose(0,1)
    e,a,s,g,r,v=err.unbind(-1)
    unc=(.78*(e+.06).log()+.22*(a+.06).log())
    # Group sizes are corrected before taking soft maxima so multiple
    # closely related models do not receive automatic preference.
    prior=meta.new_tensor([1./9]*9+[.25]*4+[.50,.50,1.]).log()
    c=meta[:,22].abs()
    w=unc+(.15*s.clamp_max(3.)+.12*(v-1.1).relu().clamp_max(3.))
    lag=(c-.8).relu().clamp_max(3.)
    damp=(.18*lag[:,None])*(torch.arange(16,device=f.device)<9)
    z=-(w+damp)*13.+prior
    logits=torch.stack((e*0.,-20.*(e+.06).log()+prior,-20.*(a+.06).log()+prior,
                        -20.*unc+prior,z,-7.*unc+prior,z.masked_fill(
                        torch.arange(16,device=f.device)<9,-torch.inf)),-2)
    base=logits.softmax(-1)@f
    # Smooth transfer-shrinkage features. All are bounded independently
    # of a new dataset, query batch, index, file or physical unit.
    common=torch.stack((e,a,s,g,r,v),-1).asinh().clamp(-3.,3.)
    c0=meta.asinh().clamp(-3.,3.)
    phi=torch.cat((c0.unsqueeze(0).expand(f.size(0),-1,-1),
                   common.flatten(2),gram.diagonal(dim1=-2,dim2=-1).clamp_max(3.)),2)
    return f,u,base,phi


def target(x):
    y=d.ctr(x["y"].flatten(0,1))
    # Majorize the true RMS ratio by a weighted quadratic. The action
    # allocation, response scale and sampling count are common to all fits.
    u=x["scale"].flatten()
    w=1./(d.rms(y)+.12*u).clamp_min(1.e-30)
    name=d.rms(y).sum().clamp_min(1.e-30)
    return y/u[:,None],w*u.square()/name


def model(x):
    f,u,b,phi=features(x)
    # Closed-form reduced-rank, data-conditioned stacks. Include an
    # intercept and allow regularization toward either replay or zero.
    # Suppress redundant duplicate candidates for the free stack.
    idx=[0,1,2,3,4,5,6,9,10,11,12,13,14]
    basis=torch.cat((f[:,:,idx],b[:,:,3:5]),2)
    return b,u,phi,basis


def weights(x):
    # Build the design using a constant, one statistic per global
    # context and a shared coefficient dictionary. Coefficients in this
    # basis have a direct linear dependence on exterior observables.
    b,u,phi,f=model(x)
    y,w=target(x)
    M=f.transpose(-1,-2)
    target0=torch.stack((y.expand(f.shape[0],-1,-1)-b[:,:,3],
                          y.expand(f.shape[0],-1,-1),y.expand(f.shape[0],-1,-1)-b[:,:,6]),-1)
    H=torch.einsum("bnik,bnij,n->bnkj",M,M,w)/16.
    P=torch.einsum("bnik,bnij,n->bnkj",M,target0,w)/16.
    return b,u,phi,f,H,P


def transform(phi,mean,sd):
    a=((phi-mean)/sd).clamp(-3.,3.)
    return torch.cat((torch.ones_like(a[...,:1]),a),-1)


def gram_entity(z,X):
    b,u,phi,f,H,P=z
    # Form the exact normal equations. A temporary flattened form is
    # avoided by conditioning only the first 41 context measures.
    F=H.size(-1)
    A=H.shape[0]
    t=X.size(-1)
    temp=torch.einsum("bnj,bnkl->bnjkl",X,H)
    r=torch.einsum("bni,bnjkl->bikjl",X,temp)
    v=torch.einsum("bni,bnkl->bikl",X,P)
    return r.reshape(A,t*F,t*F),v.reshape(A,t*F,3)


def eval_entity(z,coeff,X):
    b,u,phi,f,H,P=z
    pred=torch.einsum("bnj,bjkc,bnkp->bncp",X,coeff.unflatten(1,(-1,f.size(-2))),f)
    add=torch.stack((b[:,:,3],b[:,:,3]*0.,b[:,:,6]),2)
    return pred+add


def solve(A,B):
    # Use explicit Cholesky and check the solve. Do not accept a failed
    # or singular solution silently. Each factor is strictly regularized.
    C=(A+A.transpose(-1,-2))*.5
    x=torch.cholesky_solve(B.contiguous(),torch.linalg.cholesky(C.contiguous()))
    assert torch.isfinite(x).all()
    error=(A@x-B).abs().amax()
    assert error<=1.e-9*(1.+B.abs().amax()),float(error)
    return x


def stack(cells):
    A=sum(z[-2].sum(1)for z in cells)/len(cells)
    P=sum(z[-1].sum(1)for z in cells)/len(cells)
    I=torch.eye(A.size(-1),device=A.device,dtype=D)
    return solve(A+.002*I,P)


def fit(prepared,train):
    cells=[prepared[k]for k in train]
    phi=torch.cat([z[2][:,:,:41]for z in cells],1)
    mean=phi.mean(1,True)
    sd=phi.std(1,keepdim=True).clamp_min(.3)
    H=0.
    P=0.
    for z in cells:
        M,R=gram_entity(z,transform(z[2][:,:,:41],mean,sd))
        H=H+M/len(cells)
        P=P+R/len(cells)
    eye=torch.eye(H.size(-1),device=H.device,dtype=D)
    coefs=[solve(H+w*eye,P)for w in COSTS]
    return mean,sd,stack(cells),coefs


def infer(z,fitted):
    b,u,phi,f,H,P=z
    mean,sd,coeff,coefs=fitted
    c=transform(phi[:,:,:41],mean,sd)
    x=eval_entity(z,coeff,torch.ones_like(c[:,:,:1]))[:,:,:1]
    preds=[eval_entity(z,v,c)for v in coefs]
    return torch.cat((b,x,*preds),2)*u[None,:,None,None]


LABELS=ARMS[:8]+tuple(k+str(i)for i in range(3)for k in ARMS[8:])


def run(root,bank,parts=1,slot=0):
    prepared={k:weights(v)for k,v in bank.items()}
    output=[]
    start=time.time()
    for j,p in enumerate(sorted({k[0]for k in bank})):
        if j%parts!=slot:continue
        train=[k for k in bank if k[0]!=p]
        fit0=fit(prepared,train)
        for g in (14,4):
            x=bank[p,g]
            y=d.ctr(x["y"].flatten(0,1))
            field=infer(prepared[p,g],fit0)
            assert torch.isfinite(field).all()and field.size(2)==len(LABELS)
            err=d.rms(field-y[None,:,None]).sum(1)/d.rms(y).sum()
            for k,tag in enumerate(d.MODES):
                for i,a in enumerate(LABELS):
                    output.append(dict(p=p,gap=g,mode=tag,method=a,error=float(err[k,i])))
            print(p,g," ".join(f"{t:.5f}"for t in err[:,4]),
                  float(err.min()),LABELS[int(err[0].argmin())],round(time.time()-start),flush=True)
    table(root/f"dev{slot}.csv",output)
    print("end",slot,flush=True)


if __name__=="__main__":
    job,home,path,*opt=sys.argv[1:]
    torch.set_num_threads(4)
    run(Path(job),rows(Path(path),"cpu"),*map(int,opt))
