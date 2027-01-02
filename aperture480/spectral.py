"""Training-only calibration, preconditioned backprojection and ridge inverse.

Construct the inverse in receiver space. A has shape [retained, 256**2].
P = (A A.T + rho I)^(-1) A gives the least-squares correction r @ P.
The image resolution is P.T @ A. Never form the image Gram.
"""
import math,sys,time,json
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from phase import forward,refine,start,grid,extract,kernel,mapmatrix,NT,fit,infer
from stage import put,sha

def spec(x,n):
    return torch.fft.rfft(x,norm='ortho')[:,:,:n]/35000.

def real(z):
    return torch.view_as_real(z.contiguous()).flatten(1)

def calibrate(theta,x,Y,n,k):
    mats=[]
    filters=[]
    for i in range(32):
        filt=kernel(theta[i],x,Y[:,i],n,k,.0005)
        mat=mapmatrix(theta[i],filt)
        filters.append(filt)
        mats.append(torch.view_as_real(mat).permute(1,2,0).reshape(-1,len(mat)).contiguous())
    return torch.cat(mats),torch.stack(filters)

@torch.no_grad()
def load_angles(root,task,x,y):
    pattern=[root/'phase'/f'phase{j}.npz'for j in range(0 if task=='sv' else 4,4 if task=='sv'else 8)]
    if all(p.exists()for p in pattern):
        a=np.concatenate([np.load(p)['theta'] for p in pattern],axis=0)
        if np.isfinite(a).all() and a.shape==(32,3):return torch.from_numpy(a).cuda()
    a,b=[u.float()for u in grid()]
    params=[]
    z=x.flatten(1)
    Y=spec(y,400)
    for i,(d,w)in enumerate(infer(x,y,128)):
        theta=start(fit(d,w,128))
        for nf,it,h in [(42,8,2),(93,8,3),(189,6,4),(352,5,6)]:
            theta,_=refine(z[:512],Y[:512,i],theta,a,b,nf,it,h)
        params.append(theta)
    return torch.stack(params)

def normalize(M,x,y,n,mode):
    # Same weight for each real and imaginary pair. Source-only whitening.
    E=real(y)-x@M.T
    bias=E.mean(0)
    u=(E-bias).view(-1,32,n,2).square().sum(3).mean(0)
    power=y.abs().square().mean(0)
    v=F.avg_pool1d(u[:,None],7,1,3,count_include_pad=False)[:,0]
    if mode==0:w=torch.ones_like(u)
    elif mode==1:w=(v+.06*v.mean()).rsqrt()
    elif mode==2:w=(v+.6*v.mean()).rsqrt()
    elif mode==3:w=(v+.015*v.mean()).pow(-.25)
    elif mode==4:w=(power+.02*power.mean()).rsqrt()
    else:raise ValueError(mode)
    w=w[...,None].expand(-1,-1,2).flatten().contiguous()
    w=w/(((M.square().sum(1)*w.square()).sum()/M.shape[1]).sqrt())
    return M*w[:,None],bias,w,(u.sum()/power.sum()).sqrt()

def gram(A):
    # Chunked accumulation in FP64 prevents cancellation in the small modes.
    Q=A.new_zeros(A.shape[0],A.shape[0],dtype=torch.float64)
    for block in A.split(4096,1):
        a=block.double()
        Q.addmm_(a,a.T)
    return Q

def inverse(A,T,rho):
    T.diagonal().add_(rho)
    L,info=torch.linalg.cholesky_ex(T)
    T.diagonal().sub_(rho)
    assert int(info)==0
    P=torch.empty_like(A)
    for j in range(0,A.shape[1],4096):
        P[:,j:j+4096]=torch.cholesky_solve(A[:,j:j+4096].double(),L).float()
    return P

def check(A,P,rho):
    q=torch.randn(12,A.shape[0],device=A.device,generator=torch.Generator(device='cuda').manual_seed(4121))
    u=q@P
    b=((q-u@A.T)@A)
    return float((b-rho*u).norm()/((q@A).norm()+1.e-10))

class Resolver:
    def __init__(self,A,P,bias,w):
        self.A,self.P,self.bias,self.w=A,P,bias,w
    def data(self,Y):return (real(Y)-self.bias)*self.w
    def update(self,x,v):return x+(v-x@self.A.T)@self.P
    def iteration(self,v,iters,l1):
        u=v@self.P
        z=torch.zeros_like(u)
        dual=z.clone()
        for i in range(1,max(iters)+1):
            if i>1:u=self.update(z-dual,v)
            nxt=(u+dual-l1).clamp(0,1)
            dual=dual+u-nxt
            z=nxt
            if i in iters:yield i,z

def score(z,x):
    e=z-x
    return float((e.norm(dim=1)/x.norm(dim=1)).mean())

def tick():
    torch.cuda.synchronize()
    return time.perf_counter()

def eval_set(t,x,v,thresholds=(0.,.015,.06,.20),iters=(1,4,12,32)):
    rows=[]
    for l1 in thresholds:
        for j,z in t.iteration(v,iters,l1):
            rows.append((l1,j,score(z,x)))
    return rows

@torch.no_grad()
def grid_search(home,folder,slot):
    task='sv'if slot<4 else 'sm'
    unit=slot%4
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    t0=tick()
    path=home/'preview'/task
    x=extract(path,'pressure',2304)
    wave=extract(path,'signal',2304)
    theta=load_angles(home,task,x,wave)
    z=x.flatten(1)
    print('geometry',task,unit,'range',theta[:,1:].amin(0).tolist(),theta[:,1:].amax(0).tolist(),flush=True)
    # The travel estimate used the whole training prefix. These calibration
    # residuals and ranking sets remain development evidence.
    n=[128,192,256,320][unit]
    Y=spec(wave,n)
    M,filt=calibrate(theta,z[:1536],Y[:1536],n,6)
    print('forward',task,n,round(tick()-t0,2),flush=True)
    rows=[]
    for mode in (0,1,2,3):
        A,bias,w,res=normalize(M,z[1536:2048],Y[1536:2048],n,mode)
        T=gram(A)
        print('whitened',task,n,mode,float(res),round(tick()-t0,2),flush=True)
        for rho in (.005,.04,.3):
            P=inverse(A,T,rho)
            err=check(A,P,rho)
            assert err<.001,err
            op=Resolver(A,P,bias,w)
            v=op.data(Y[2048:])
            report=eval_set(op,z[2048:],v,iters=(1,4,12,32))
            best=min(report,key=lambda z:z[-1])
            print('inverse',task,n,mode,rho,'min',best,round(tick()-t0,2),flush=True)
            for l1,j,q in report:rows.append(dict(n=n,mode=mode,rho=rho,l1=l1,step=j,error=q))
            del op,P
        del T,A
    put(folder/f'sweep{slot}.json',dict(task=task,slot=slot,wall=tick()-t0,rows=rows))
    print('done',task,n,min(rows,key=lambda r:r['error']),round(tick()-t0,2))

if __name__=='__main__':
    folder=Path(sys.argv[1])
    grid_search(folder.parent,folder,int(sys.argv[2]))
