"""Temperature observability across resolutions with fixed physical cell averages.

All directions are chosen at coarse resolutions. The fine nonlinear solver
uses the same streamfunction coefficients, including the same amplitudes.
"""
import sys,time,json,math
from pathlib import Path
import torch
import numpy as np
from . import turnover as T,crosswave as C,bank as B

def quadrature(n):
    # Average each Fourier x sine basis over the same physical rectangles.
    i=torch.fft.fftfreq(n,1/n,dtype=torch.float64)
    j=torch.fft.rfftfreq(n,1/n,dtype=torch.float64)
    t=(torch.arange(20,dtype=torch.float64)+.5)[:,None]/20
    x=torch.exp((2j*math.pi*t)*i)*torch.sinc(i/20.)
    z=(math.pi*t*j).sin()*torch.sinc(j/40.)
    return x,z.T.to(torch.complex128),1.-t.T

def frame(n):
    x,z,base=quadrature(n)
    def cell(q):
        return ((x@(1j*q[:,1]))@z).real*(2./(n*n))+base
    return cell

def matrix(n,refine,ra,pr,gap,cols):
    dt=.025/refine
    s=round(gap/dt)
    b=T.configuration(1,n,n,dt,ra,pr,.05)
    # At conduction there is no horizontal scattering at first order.
    ix=torch.tensor([c[0]for c in cols])
    q=[]
    for start in range(0,len(cols),24):
        idx=ix[start:start+24]
        f=T.basis(b,cols[start:start+24])
        q.append(f[torch.arange(len(idx)),:,idx])
    q=torch.cat(q)
    half=b.half[:,ix].transpose(0,1)
    force=b.force[:,ix].transpose(0,1)
    lift=b.lift[ix]
    tr=b.trace[ix]
    x,z,_=quadrature(n)
    a=x[:,ix].T[:,:,None]*(4j/(n*n))
    fields=[]
    for t in range(15):
        fields.append((a*(q[:,1]@z)[:,None,:]).real)
        if t==14:break
        for _ in range(s):
            u=q*half
            v=u+dt*u.flip(1)*force
            w=.75*u+.25*(v+dt*v.flip(1)*force)
            q=((1./3)*u+(2./3)*(w+dt*w.flip(1)*force))*half
            q[:,0]-=((q[:,0,:,None]*tr).sum(1,keepdim=True)*lift).sum(-1)
    return C.project(torch.stack(fields,1).numpy())[0]

def direction(G,epsilon,vel):
    # Joint average target and worst-grid-compatible exterior via a
    # quadratically penalized mean-square relaxation.
    h=np.mean(G,axis=0)[:,124:]/4.
    a=np.concatenate([g[:,:124]for g in G],1)
    a=a/math.sqrt(a.shape[1])
    mat=a@a.T
    mat+=epsilon**2*(vel@vel.T+1.e-10*np.eye(len(mat)))
    L=np.linalg.cholesky(mat)
    u,s,_=np.linalg.svd(np.linalg.solve(L,h),full_matrices=False)
    w=np.linalg.solve(L.T,u[:,0])
    w=w/np.linalg.norm(w@vel)
    return w,dict(eps=epsilon,ratio=float(s[0]),y=float(np.linalg.norm(w@h)),
                  x=float(np.linalg.norm(w@a)),max_error=max(float(abs(w@g[:,:124]).max())for g in G))

def normmap(cols):
    b=T.configuration(1,48,48,.025,1.e5,1.,.05)
    out=[]
    for j in range(0,len(cols),32):
        q=T.basis(b,cols[j:j+32])
        v=torch.fft.irfft2(q[:,:1]*b.v)
        out.append(v.flatten(1).numpy()/48.)
    return np.concatenate(out)

def experiment(n,refine,ra,pr,gap,cols,weights,amp,test=False):
    s=round(gap/.025)*refine
    box=T.configuration(2*len(amp),n,n,.025/refine,ra,pr,.05)
    box.frame=frame(n)
    q,size=T.initial(box,cols,weights)
    if abs(size-1.)>2.e-10:raise AssertionError(("rms",size))
    sign=torch.tensor([1.,-1.],dtype=torch.float64)
    v=(torch.tensor(amp,dtype=torch.float64)[:,None]*sign).flatten()
    init=q[None]*v[:,None,None,None]
    if test:
        r=C.project(T.replay(box,q[None],s,True))[0][0]
        m=weights@matrix(n,refine,ra,pr,gap,cols)
        ref=C.project(T.replay(box,q[None]*0.,s,True))[0][0]
        np.testing.assert_allclose(r-ref,m,rtol=0,atol=5.e-11)
    fields=T.replay(box,init,s)
    if not np.isfinite(fields).all()or np.max(abs(fields))>3.:raise ValueError("nonlinear")
    x,_=C.project(fields)
    delta=C.project(fields-box.frame(torch.zeros_like(init)).numpy()[:,None])[0]
    out={}
    for i,amplitude in enumerate(amp):
        u,w=x[2*i:2*i+2]
        st=T.compare(u,w)
        ext=delta[2*i:2*i+2,:124]
        gap_error=.5*abs(ext[0]-ext[1])
        st.update(max_error=float(gap_error.max()),mean_error=float(B.rms(gap_error)),
               wall=box.wall_error(),motion=float(B.rms(ext.ravel())),velocity=size*amplitude)
        out[str(amplitude)]=st
        if test and amplitude<=1.e-6:
            np.testing.assert_allclose((u-w)*(.5/amplitude),m,rtol=0,atol=5.e-8)
    return out

def run(path,count=4):
    torch.set_num_threads(1)
    tic=time.perf_counter()
    cols=T.potentials()
    vel=normmap(cols)
    out=[]
    for ra,pr,gap in [(1.e5,1.,.2),(1.e5,10.,.5),(2.e6,1.,.2),(2500.,.7,.5)][:count]:
        params=(ra,pr,gap,cols)
        design=[(48,1),(72,2),(80,3)]
        gg=[matrix(n,f,*params)for n,f in design]
        curve=[]
        for e in (1.e-6,1.e-5,.0001,.001,.01):
            w,st=direction(gg,e,vel)
            curve.append(st)
            if e==.0001:pin=w
        print(ra,pr,np.round([[t["x"],t["y"],t["max_error"]]for t in curve],8),flush=True)
        steps=[]
        for n,f in [(48,1),(80,3),(96,3),(120,4)]:
            res=experiment(n,f,*params,pin,[1.e-6,.001,.003,.01,.03],test=(n==48))
            steps.append(dict(n=n,refine=f,tests=res))
            print(n,f,"error, lower, ratio, floor/hold",*(np.round([r["max_error"],
                r["lower"],r["lower"]/max(r["max_error"],1.e-25),r["hold"]],7)
                for r in res.values()),"s",round(time.perf_counter()-tic,1),flush=True)
        out.append(dict(ra=ra,pr=pr,gap=gap,design=design,ridge=.0001,
                       source=pin.tolist(),curve=curve,steps=steps))
    with path.open('x',encoding='utf8')as f:json.dump(out,f,indent=1,allow_nan=False)
if __name__=="__main__":run(Path(sys.argv[1]),*map(int,sys.argv[2:]))
