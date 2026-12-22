"""Build conditional linear estimators directly from sampled propagation laws.

Each column is an entire spatio-temporal evolution, evaluated at the chosen
sensors and at both hidden times. Conditional features are constructed on
exterior samples only. No target responses or equation identifiers required.
"""
from functools import lru_cache
import math
import numpy as np
import torch
from . import plans
from .layout import CENTER

def frequencies(num=256):
    q=np.arange(num)+.5
    radii=np.sqrt(-2*np.log(q/num))
    a=2*np.pi*(.61803398875*q%1.)
    return radii,np.cos(a),np.sin(a)

def specs():
    # relation, travel in coarse cells per stored frame, envelope, bandwidth
    a=[(0,c,1.,w) for c in (.155,.185,.215,.255,.31,.39)
       for w in (.48,.85,1.4)]
    a+=[(1,c,1.,w) for c in (-3.,-1.8,-1.,-.45,.45,1.,1.8,3.)
        for w in (.63,1.4)]
    a+=[(2,c,1.,w) for c in (.18,.6,1.2,2.)for w in (.5,1.3)]
    return a

def sample(coords,row):
    typ,speed,_,w=row
    r,a,b=frequencies()
    x,z,t=coords.T[:,:,None].astype(float)
    k=r/w
    if typ==0:
        # Coherent characteristic cones. Include angular and speed spread.
        phase=k*(a*x+b*z-speed*t)
        frame=np.column_stack((np.cos(phase),np.sin(phase)))/np.sqrt(len(k))
        return frame
    # Convected anomalies with a narrow vertical wave number. Large rolls
    # and fine eddies co-exist and have distinct phase response.
    j=np.arange(len(r))
    kx=k*a
    kz=k*b*.38
    v=speed if typ==1 else np.where((j%3)==1,-speed,speed)
    f=v*kz+np.cos(j*2.4)*(.06+.16*abs(speed)*k)
    short=kx*x+kz*z-t*f
    kx2=(1+j%4)*np.pi/10
    kz2=(1+(j//5)%3)*np.pi/20
    big=kx2*x+kz2*z*np.sign(b)-t*(.15*speed*kx2+.026*np.sin(j))
    return np.column_stack((np.cos(short),np.sin(short),.57*np.cos(big),.57*np.sin(big)))/np.sqrt(len(j)*1.325)

def covariance(plan):
    coords=np.concatenate((plan,np.column_stack((CENTER,np.ones(16))),
                            np.column_stack((CENTER,2*np.ones(16)))))
    grams=[]
    for row in specs():
        phi=sample(coords,row)
        g=phi@phi.T
        dt=np.subtract.outer(coords[:,2],coords[:,2])
        if row[0]==0:
            g*=np.exp(-.5*(dt*(.024*row[1]/row[3]+.012))**2)
            noise=.003
        else:
            g*=np.exp(-.5*(dt*(.14+.13*abs(row[1])))**2)
            noise=.035
        grams.append(g+np.eye(len(g))*noise)
    g=np.stack(grams)
    tr=np.concatenate((np.eye(len(g[0]))[:75],
                        np.eye(len(g[0]))[-16:]-np.eye(len(g[0]))[-32:-16]))
    return tr@g@tr.T

def condition(g):
    """Restricted posterior. Unknown common scalar origin removed exactly."""
    n=g.shape[-1]-16
    K=g[:,:n,:n]
    B=g[:,:n,n:]
    inv=np.linalg.inv(K)
    r=inv.sum(-1,keepdims=True)
    mass=r.sum(1,keepdims=True)
    prec=inv-r@r.transpose(0,2,1)/mass
    logdet=np.linalg.slogdet(K)[1]+np.log(mass.ravel())
    gain=prec@B
    resid=g[:,n:,n:]-B.transpose(0,2,1)@gain
    prior=g[:,n:,n:]
    return dict(prec=prec,logdet=logdet,gain=gain,resid=resid,prior=prior)

def posterior(z,ops,temperature=1.):
    n=z.shape[-1]
    p=ops["prec"]
    a=z@p.reshape(-1,n).T
    q=(a.view(len(z),-1,n)*z[:,None]).sum(-1).clamp_min(1.e-7)/(n-1)
    logit=-.5*(ops["logdet"]+q.log()*(n-1))
    prob=torch.softmax(logit/temperature,-1)
    means=(z@ops["gain"].transpose(1,2).reshape(-1,n).T).view(len(z),-1,16)
    return means,q,logit,prob

def tensors(ops,device):
    return {k:torch.as_tensor(np.ascontiguousarray(v),device=device,dtype=torch.float32)for k,v in ops.items()}

def dct():
    q=torch.arange(4,dtype=torch.float64)
    b=torch.cos(math.pi/4*(q[:,None]+.5)*q[None,:])/math.sqrt(2.)
    b[:,0]/=math.sqrt(2.)
    return torch.kron(b,b).float()
