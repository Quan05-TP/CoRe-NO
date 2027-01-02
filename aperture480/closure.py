"""Cross-channel consistency under an unknown timing and gain field.

Fit a shrinkage precision for source waveforms. For each measured waveform
minimize a quadratic energy of its counter-transformed spectrum. Affine log
gain is zero mean so the restricted transformation has unit determinant.
The two horizon updates use progressively wider frequency bands.
"""
from pathlib import Path
import math,time,sys
import torch
from spectral import spec,real,tick
from reliability import transform,drift
from stage import sha,put
from rangefit import extract

def frame(n,device):
    m=torch.arange(n,device=device)
    t=m[:,None]*m[None,:]*math.pi/n+.5*math.pi*m[:,None]/n
    Q=math.sqrt(2./n)*t.cos()
    Q[0]/=math.sqrt(2.)
    return Q

def subspace(mode,device):
    if isinstance(mode,tuple):
        assert len(mode)==2 and all(v.ndim==2 and v.size(1)==32 and v.device==device for v in mode)
        return mode
    z=frame(32,device)
    if mode=='free':return z,z[1:]
    if mode=='slow':return z[:12],z[1:12]
    if mode=='piece':
        u=torch.eye(4,device=device).repeat_interleave(8,1)/math.sqrt(8.)
        return u,frame(4,device)[1:]@u
    raise ValueError(mode)

class Precision:
    def __init__(self,Y,n,strength=1.e-3):
        self.n=n
        d=Y[:,:,:n]
        self.m=d.mean(0)
        r=d-self.m
        e=r.abs().square().mean(0)
        self.w=(e+.02*e.mean()).rsqrt()
        z=real(r*self.w).double()
        C=(z.T@z)/len(z)
        C.diagonal().add_(strength)
        self.Q=torch.cholesky_inverse(torch.linalg.cholesky(C)).float()
    def corr(self,Y):
        return real((Y[:,:,:self.n]-self.m)*self.w)
    def energy(self,Y):
        a=self.corr(Y)
        return (a*(a@self.Q)).sum(1)
    def one(self,Y,dt,dg,mode='free',pen=(1.,10.),jac='exact',geometry=False,
            damping=.004):
        # dt and dg are estimates of the forward perturbation. Differentiating
        # the inverse gain and phase gives opposite signs to forward nuisance.
        T,G=subspace(mode,Y.device)
        Y=Y[:,:,:self.n]
        y=transform(Y,-dt,-dg)
        omega=torch.arange(self.n,device=Y.device)*(2j*math.pi/2030.)
        v=self.corr(y)
        e=(v@self.Q).view(len(v),32,-1)
        def group(x):
            return torch.view_as_real(x*self.w).flatten(2)
        J=torch.stack((group(y*omega),-group(y)),2)
        g=(J@e[...,None]).squeeze(-1)
        a=J.flatten(0,1)
        W=self.Q.view(32,self.n*2,-1)
        U=(J.permute(1,0,2,3).reshape(32,-1,self.n*2)@W).view(32,len(v),2,32,self.n*2)
        H=(U.permute(3,1,0,2,4).reshape(32*len(v),64,-1)@
               J.permute(1,0,3,2).reshape(32*len(v),-1,2))
        H=H.reshape(32,len(v),32,2,2).permute(1,2,3,0,4).reshape(len(v),64,64)
        if jac=='exact':
            dtt=(group(y*omega*omega)*e).sum(-1)
            dgg=-(J[:,:,1]*e).sum(-1)
            dtg=-(J[:,:,0]*e).sum(-1)
            H.diagonal(dim1=1,dim2=2)[:,0::2].add_(dtt)
            H.diagonal(dim1=1,dim2=2)[:,1::2].add_(dgg)
            H.diagonal(offset=1,dim1=1,dim2=2)[:,::2].add_(dtg)
            H.diagonal(offset=-1,dim1=1,dim2=2)[:,::2].add_(dtg)
        basis=Y.real.new_zeros(64,len(T)+len(G))
        basis[::2,:len(T)]=T.T
        basis[1::2,len(T):]=G.T*.08
        x=torch.stack([dt,dg],dim=2).flatten(1)
        prec=x.new_tensor([pen[0],pen[1]/.08**2]).repeat(32)
        L=basis.T@(H@basis)+basis.T@(prec[:,None]*basis)
        L=.5*(L+L.transpose(1,2))
        if geometry:
            # Local GN curvature incl. prior, before any solver damping.
            # Return a reduced basis in the original time/gain units.
            assert jac=='gn'
            return L,basis
        b=(g.flatten(1)+x*prec)@basis
        L.diagonal(dim1=1,dim2=2).add_(damping*L.diagonal(dim1=1,dim2=2).abs()+.002)
        if jac=='exact':
            eigs,Q=torch.linalg.eigh(L)
            step=(Q@((Q.transpose(1,2)@b[...,None])/eigs.clamp_min(.15)[...,None]))[...,0]
        else:step=torch.linalg.solve(L,b[...,None])[...,0]
        move=step@basis.T
        dx,dy=move[:,0::2],move[:,1::2]
        scale=torch.maximum(dx.abs().amax(1)/3.,dy.abs().amax(1)/.15).clamp_min(1.)[:,None]
        dx,dy=dx/scale,dy/scale
        # A short per-record line search prevents increased profile energy.
        choices=Y.real.new_tensor([0.,1.,.4,.12])[:,None,None]
        tt=dt[None]-choices*dx[None]
        gg=dg[None]-choices*dy[None]
        y1=transform(Y[None],-tt,-gg)
        e1=self.energy(y1.flatten(0,1)).view(len(choices),len(Y))
        e1+=pen[0]*tt.square().sum(-1)+pen[1]*(gg/.08).square().sum(-1)
        pick=e1.argmin(0)
        u=torch.arange(len(v),device=Y.device)
        return tt[pick,u],gg[pick,u]

@torch.no_grad()
def solve(models,Y,mode='free',pen=(1.,1.),jac='gn',iters=4):
    dt=Y.real.new_zeros(Y.shape[:2])
    dg=dt.clone()
    for model in models:
        for _ in range(iters):
            dt,dg=model.one(Y,dt,dg,mode,pen,jac)
    return transform(Y,-dt,-dg),dt,dg

@torch.no_grad()
def experiment(root,slot):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    task='sv'if slot<4 else 'sm'
    src=root.parent/'preview'/task
    z=extract(src,'signal',2304)
    y=spec(z,128)
    t=tick()
    variant=slot%4
    strength=[.00001,.0005,.01,.00001][variant]
    models=[Precision(y[:2048],n,strength) for n in (14,26,44)]
    results=[]
    print('ready',task,variant,round(tick()-t,3),flush=True)
    for k in ('clean','sector2','smooth2','independent2','smooth5'):
        orig=y[2048:]
        mixed,dt,dg=drift(orig,torch.arange(len(orig),device=y.device),k)
        for mode in ('free','piece','slow'):
            for p in (.01,1.,50.):
                tick0=tick()
                a,b,c=solve(models,mixed,mode=mode,pen=(p,p),jac='gn' if variant!=3 else 'exact',iters=4)
                err=lambda x:float(x.square().mean().sqrt())
                rel=lambda x:float(((x-orig).flatten(1).norm(dim=1)/orig.flatten(1).norm(dim=1)).mean())
                row=dict(kind=k,mode=mode,pen=p,delay=err(b-dt),gain=err(c-dg),err=rel(a),
                         uncorrected=rel(mixed),seconds=tick()-tick0)
                print(k,mode,p,*[round(row[s],5)for s in ('delay','gain','err','uncorrected','seconds')],flush=True)
                results.append(row)
    put(root/f'c{slot}.json',dict(task=task,variant=variant,rows=results,elapsed=tick()-t))
    print('end',task,variant,round(tick()-t,2),flush=True)

if __name__=='__main__':experiment(Path(sys.argv[1]),int(sys.argv[2]))
