"""Check the registered transport on realized forecast errors in physical coordinates.

Pure NumPy, independently derived from the block operator. Contrasts
are rescored with identical means, variances, measured clocks and units.
No coefficient or threshold can be refitted on the forecast challenges.
"""
import numpy as np

LAW=("full","noPhase","noBand","diagonal","conjugate","otherFace")
DOMAINS=("complete","outer","deep","deepReal","deepComplex","deepMean","deepFine")
STAT=("cost","whitened","square","innovation","movement","rotated","across")
W=(len(LAW),len(DOMAINS),len(STAT))


def frame(t):
    # Rows in [four increments, four rows, ten vertical coordinates].
    q=np.asarray(t,dtype=np.float64).reshape(-1,4,4,10)
    a=np.stack([q[...,:5],q[...,9:4:-1]],-1)
    u,v,s,w=a.transpose(1,0,3,4,2)
    r=np.stack([.5*(u+v+s+w),.5*(u-v+s-w),(u-s)/np.sqrt(2.),(v-w)/np.sqrt(2.)],2)
    k=np.cos(np.pi/4.*(np.arange(4)[:,None]+.5)*np.arange(4))
    return r@(k/np.linalg.norm(k,axis=0))


def operator(x,w):
    # x[..., depth, time, face, frequency], w is the coefficient head.
    # Construct complex and cross-band contributions without index arrays.
    one=x[:,:4]
    two=np.concatenate([x[:,:1,:,::-1],x[:,:3]],1)
    family=np.stack([one,two,one[...,::-1]],-1)
    mag=np.array([1.,.65,.6])[None,None,None,None,None,:]
    weight=w.reshape(-1,4,4,2,4,3)*mag
    real=family*weight[:,:,(0,1,2,2)]
    imag=family[:,:,(0,1,3,2)]*weight[:,:,3:4]*np.array([0.,0.,-1.,1.])[None,None,:,None,None,None]
    return real,imag


def paths(z,weights):
    r,i=operator(z,weights)
    u=r+i
    full=u.sum(-1)
    diff=operator(z[:,:,:,::-1],weights)
    other=(diff[0]+diff[1]).sum(-1)
    def pad(y):
        return np.concatenate([z[:,:1]*0.,y],1)
    v=(full,r.sum(-1),u[...,:2].sum(-1),full*0.,(r-i).sum(-1),other)
    return tuple(pad(k)for k in v),pad(i.sum(-1)),pad(u[...,2])


def selection():
    d,t,side,b=np.indices((5,4,2,4))
    return (d>=0,d<3,d>=3,(d>=3)&(t<2),(d>=3)&(t>=2),
            (d>=3)&(b==0),(d>=3)&(b>=1))


def variance(l):
    profile=.83*np.outer([1.35,.84,.66,.66],[1.18,1.,.8,.58])
    return profile[None,None,:,None,:]**2*np.exp(l.reshape(-1,5,4,2,4))


def split(law):
    val=np.array(law,dtype=np.float64)
    w,l,g,amp,t=np.split(val,[384,544,545,546],1)
    assert w.shape[1]==384 and t.shape[1]==1 and np.all(g>0.)
    return w,l,g,amp,t


def assess(y,m,law):
    # The training loss models the error with the original finite-stride
    # reader m rather than the small-step interpolation of the action.
    w,l,g,amp,t=split(law)
    z=frame((np.asarray(m,float)-y)*40./g)
    scale=variance(l)
    pred,rot,high=paths(z,w)
    output=[]
    for shift in pred:
        raw=(z-shift)**2
        standardized=raw/scale
        cost=.5*(standardized+np.log(scale))
        # Omit the common scale Jacobian and constant Gaussian term.
        # Compare costs only between hypotheses for the same row.
        v=np.stack([cost,standardized,z*z,raw,shift*shift,rot*rot,high*high],-1)
        output.append(np.stack([v[:,s].mean(1)for s in selection()],1))
    return np.stack(output,1)


def reproduce(law,strip):
    # Predict the directional variance in two independent ways. This one
    # propagates a row vector through each coefficient layer with NumPy.
    n=len(strip)
    w,l,g,amp,t=split(law)
    sel=np.zeros((5,4,4,10),float)
    sel[0,-1,:,3:7]=1.
    for a in range(4):
        i=2*(a//2)
        j=3+2*(a%2)
        sel[a+1,-1,i:i+2,j:j+2]=1.
    assert (sel[1:].sum(0)==sel[0]).all()
    act=sel.reshape(1,5,160)*np.asarray(strip,float)[:,None,:]*40.
    v=variance(l)*amp.reshape(n,1,1,1,1)**2
    energy=(act**2).sum(-1)
    weight=w.reshape(n,4,4,2,4,3)*np.array([1.,.65,.6])
    rhs=frame(act.reshape(-1,160)).reshape(n,5,5,4,2,4)
    def directions(model):
        out=rhs.copy()
        if model=="diagonal":
            return out
        for d in (3,2,1,0):
            f=out[:,:,d+1]
            e=f[:,:,:,:,:,None]
            real=e*weight[:,d][:,(0,1,2,2)][:,None]
            if model!="noPhase":
                c=np.array([0.,0.,1.,-1.])[None,None,:,None,None,None]
                real+=e[:,:,(0,1,3,2)]*weight[:,d,3:4][:,None]*c
            out[:,:,d]+=real[...,0]
            if d:
                out[:,:,d-1]+=real[...,1]
            else:
                out[:,:,0]+=real[:,:,:,::-1,:,1]
            if model!="noBand":
                out[:,:,d]+=real[:,:,:,:,::-1,2]
        return out
    import math
    def score(model):
        projected=(directions(model)**2*v[:,None]).sum(axis=(2,3,4,5))
        argument=energy*.5/np.sqrt(2.*np.maximum(projected,1.e-30))
        p=.5+.5*np.array([math.erf(r) for r in argument.ravel()]).reshape(n,5)
        return np.where(energy>0,p,0.)
    return np.concatenate([score(k)for k in LAW[:4]],1)
