"""Post-score observability with oracle dynamics. Never used by the estimators.

Resolve the complete historical measurement operator plus each query's
pilot and one packet. Condition a Gaussian surrogate with the generator's
amplitude envelope, not the exact fixed-norm ensemble. Values enter only
to verify Fourier rows. No fitting to internal targets.
"""
import sys,torch,numpy as np
from pathlib import Path
from . import solve79 as sim,layout74 as l,score79 as s
from .registry import table,SLOTS
from .report import read
from .report69 import archive
from reach53.budget import configure

D=torch.double
N=sim.N


def harmonics(i,k,dev):
    # Reconstruct the registered initial spectrum, independently of the draw.
    gen=torch.Generator(device=dev).manual_seed(sim.rng(i,k))
    u=lambda:torch.rand((sim.B,1,1),device=dev,generator=gen,dtype=D)
    f=torch.fft.fftfreq(N,1./N,dtype=D,device=dev)
    mask=((f[:,None]>0.)|((f[:,None]==0.)&(f[None,:]>0.)))&(torch.hypot(f[:,None],f[None,:])<=25.)
    modes=torch.stack((f[mask.nonzero()[:,0]],f[mask.nonzero()[:,1]]),-1)
    angle=2*torch.pi*u()
    stretch=1.+1.5*u()
    width=.28+.27*u()
    a=angle.cos()*f[:,None]+angle.sin()*f[None,:]
    b=angle.sin()*f[:,None]-angle.cos()*f[None,:]
    sm=torch.as_tensor(sim.WIDTH,device=dev,dtype=D).repeat_interleave(6)[:,None,None]
    shape=(-.5*((torch.hypot(a,stretch*b)/sm-1.)/width).square()).exp()[:,mask]
    shape=shape/shape.norm(dim=1,keepdim=True)
    return mask,modes,shape


def propagate(k,args,mask,j):
    t=torch.arange(85,device=mask.device,dtype=D)[:,None]
    if k==0:
        x,phi=args
        return (torch.exp(1j*t*phi[j,mask]),),(x[j,mask],)
    x,y,w,gamma,dt=args
    h=gamma[j].item()*.5
    freq=w[j,mask]
    time=dt[j]*t
    eig=(h*h-freq.square()).to(torch.complex128).sqrt()
    p=torch.exp(time*(eig-h))
    q=torch.exp(time*(-eig-h))
    scale=torch.where(eig.abs()>1.e-10,(p-q)*.5/eig,time*torch.exp(-time*h))
    return (.5*(p+q)+scale*h,scale*freq),(x[j,mask],y[j,mask])


def rows(addr,phases,modes):
    coord=torch.as_tensor(addr,device=modes.device)
    spatial=torch.exp((2j*torch.pi/N)*((coord[:,:2].double()+N//2)@modes.T))
    out=torch.cat([spatial*p[coord[:,2]]for p in phases],-1)
    return torch.cat((out.real,-out.imag),-1)


def traces(C,n):
    return C[...,n:,n:].diagonal(dim1=-2,dim2=-1).sum(-1)


def cond(C,n,noise):
    eye=torch.eye(n,device=C.device,dtype=D)
    a=C[...,:n,:n]+noise**2*eye
    L=torch.linalg.cholesky(a)
    w=torch.linalg.solve_triangular(L,C[...,:n,n:],upper=False)
    return C[...,n:,n:]-w.transpose(-1,-2)@w


def probe(matrix,B,Z,sigma):
    # Sequential Gaussian conditioning through the entire history.
    # First work in the smaller of coefficient or measurement space.
    q=torch.cat((B,Z[:,None].expand(-1,3,-1,-1)),2)
    x=q.flatten(0,2)
    if matrix.size(1)<=matrix.size(0):
        gram=matrix.T@matrix
        L=torch.linalg.cholesky(gram+sigma**2*torch.eye(len(gram),device=x.device,dtype=D))
        p=torch.linalg.solve_triangular(L,x.T,upper=False).T*sigma
        q=p.reshape_as(q)
        local=q@q.transpose(-1,-2)
    else:
        gram=matrix@matrix.T
        L=torch.linalg.cholesky(gram+sigma**2*torch.eye(len(gram),device=x.device,dtype=D))
        p=torch.linalg.solve_triangular(L,matrix@x.T,upper=False).T.reshape(*q.shape[:3],-1)
        local=q@q.transpose(-1,-2)-p@p.transpose(-1,-2)
    direct=torch.cat((B,Z[:,None].expand(-1,3,-1,-1)),2)
    raw=direct@direct.transpose(-1,-2)
    pil=torch.cat((local[:,:,:27],local[:,:,75:]),2)
    pil=torch.cat((pil[:,:,:,:27],pil[:,:,:,75:]),3)
    assert torch.allclose(pil[:,0],pil[:,2],rtol=1.e-6,atol=1.e-10)
    def after(v,n):
        c=cond(v,n,sigma)
        return c.diagonal(dim1=-2,dim2=-1).sum(-1)
    total=traces(raw,75)
    hist=traces(local,75)
    prior=after(pil,27)
    paid=after(local,75)
    short=after(raw,75)
    assert (paid>=-1.e-7).all()and(paid<=prior+1.e-7).all()and(prior<=hist+1.e-7).all()
    assert (paid<=short+1.e-7).all()
    ratio=lambda v:(v.clamp_min(0.)/total.clamp_min(1.e-40)).sqrt()
    return {k:ratio(z)for k,z in zip(("history","pilot","paid","current_only"),(hist,prior,paid,short))}


@torch.no_grad()
def run(home,i,dest,key):
    configure()
    book,order,pred=s.card(home,"field",key)
    out=[]
    g=14
    dev="cuda"
    haddr=l.past(g)[0]
    steps=np.arange(28,85,8)
    offsets=np.stack((0*steps,0*steps,steps),-1)
    grid=l.array(g)[None]+offsets[:,None,None]
    yaddr=l.TARGET[None]+offsets[:,None]
    addr=np.vstack((haddr,grid.reshape(-1,3),yaddr.reshape(-1,3)))
    for k,p in enumerate(sim.NAMES):
        label=s.db.label(p,1,g)
        def get(name):
            return torch.as_tensor(s.db.data(home,"field",book,p,1,g,name),device=dev)[i*18:(i+1)*18].double()
        h,x,v,a=map(get,("history","pilot","extra","answer"))
        selected=torch.stack([torch.as_tensor(s.tr.archive(home,b,"fixed",label,order)["action"])[i*18:(i+1)*18,:,0].long()
                            for b in SLOTS]).to(dev)
        measured=torch.cat((x[:,:,None,:].expand(-1,-1,3,-1),v),-1)
        args=sim.initial(i,k,dev)
        mask,modes,shape=harmonics(i,k,dev)
        for j in range(18):
            phi,amps=propagate(k,args,mask,j)
            M=rows(addr,phi,modes)
            r=torch.cat(amps)
            coef=torch.cat((r.real,r.imag))*2./N**2
            pred=M@coef
            h0,b0,y0=pred.split((len(haddr),8*3*75,8*32))
            minus=lambda v:v[:,16:]-v[:,:16]
            diff=max(float((u-t).abs().max())for u,t in ((h0,h[j]),(b0,measured[j].flatten()),
                     (minus(y0.view(8,32)),a[j])))
            assert diff<1.e-6,diff
            M*=shape[j].repeat(2*len(amps))
            H,B,Z=M.split((len(haddr),8*3*75,8*32))
            B=B.reshape(8,3,75,-1)
            Z=minus(Z.reshape(8,32,-1))
            Z=Z-Z.mean(1,True)
            for noise in (.0001,.01):
                values=probe(H,B,Z,noise)
                paid=values["paid"]
                action=selected[:,j]
                picked=paid[torch.arange(8,device=dev)[None,:],action]
                out.append(dict(slot=i,record=p,case=j,width=j//6,interval=j//2%3,sigma=noise,
                     history=float(values["history"].mean()),pilot=float(values["pilot"].mean()),
                     paid=float(paid.mean()),selected=float(picked.mean()),current=float(values["current_only"].mean()),
                     best=float(paid.min(-1).values.mean()),worst=float(paid.max(-1).values.mean()),
                     check=diff))
            print("complete",p,j,diff,flush=True)
    table(dest/f"unit{i}.csv",out)
    print("end",i,flush=True)

def collect(home,dest,key):
    s.card(home,"field",key)
    files=[f"unit{i}.csv"for i in SLOTS]
    data=[r for f in files for r in read(dest/f)]
    assert len(data)==2*144*2
    worst=max(float(r['check'])for r in data)
    print("verified",len(data),worst)
    out=[]
    for p in sim.NAMES:
        for noise in (.0001,.01):
            for b in (-1,0,1,2):
                sub=[r for r in data if r["record"]==p and float(r["sigma"])==noise and
                     (b<0 or int(r["width"])==b)]
                assert len(sub)==(144 if b<0 else 48)
                row=dict(record=p,width=b,sigma=noise,n=len(sub))
                for col in ("history","pilot","current","paid","selected","best","worst"):
                    row[col]=np.mean([float(r[col])for r in sub])
                out.append(row)
                print(p,noise,b,*[round(row[k],6)for k in ("history","pilot","current","paid","selected","best","worst")])
    table(dest/"uncertainty.csv",out)
    archive(home,dest,files+["uncertainty.csv"],"oracle79_")


if __name__=="__main__":
    job,slot,path,key=sys.argv[1:]
    if slot=="collect":collect(Path(path),Path(job),key)
    else:run(Path(path),int(slot),Path(job),key)
