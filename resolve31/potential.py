"""Conditional risk in the space of actions, learned from source cases.

For any proposed common coefficients u let A_i be the response basis
predicted from calibration exterior i, with basis vectors as rows.
G_i is the Gram matrix of [A_i; -y_i] in units of one field RMSE.
Then sqrt([u,1]' G_i [u,1]) is exactly the loss on case i. Learning
the conditional *potential* requires no agreement between coordinate
frames, and also keeps the part of y_i orthogonal to range(A_i').
"""
import torch


def gram(b,y):
    p=torch.cat([b,-y[:,None]],1)
    return (p@p.transpose(1,2))/b.size(-1)


def upper(g):
    index=torch.triu_indices(g.size(-2),g.size(-1),device=g.device)
    return g[...,index[0],index[1]]


def expand(a,m):
    i,j=torch.triu_indices(m,m,device=a.device)
    inverse=i.new_empty(m,m)
    inverse[i,j]=inverse[j,i]=torch.arange(len(i),device=a.device)
    return a.index_select(-1,inverse.flatten()).unflatten(-1,(m,m))


def norm(v):
    return torch.linalg.vector_norm(v,dim=-1)


def summary(g,w,u,ridge,smooth):
    """Robustness to contamination of the responses at fixed source x.

    For each fixed A_i the worst possible loss difference under a
    corrupted outcome is exactly ||A_i' u||/sqrt(d), attained at zero.
    This is a source-conditional statement and does not presume a
    corresponding frequency of success on held-out physical systems.
    """
    a=torch.cat([u,torch.ones_like(u[:,:1])],1)
    h=g@a[:,None,:,None]
    r2=(a[:,None,:]*h[...,0]).sum(-1).clamp_min(0.)
    r0=g[:,:,-1,-1].clamp_min(0.).sqrt()
    move2=(h[:,:,:-1,0]-g[:,:,:-1,-1])*u[:,None]
    cost=move2.sum(-1).clamp_min(0.).sqrt()
    adv=((r0-r2.sqrt())*w).sum(1)
    charge=(w*cost).sum(1)
    pos=adv.clamp_min(0.)
    tol=pos/(pos+charge).clamp_min(1.e-18)
    rad=(r2+smooth**2).sqrt()
    grad=((w/rad)[...,None]*h[:,:,:-1,0]).sum(1)+ridge*u
    bound=grad.square().sum(1)/(2.*ridge[:,0])
    val=(w*rad).sum(1)+.5*ridge[:,0]*u.square().sum(1)
    start=(w*(r0.square()+smooth**2).sqrt()).sum(1)
    hit=(w*(r0>r2.sqrt()).to(w)).sum(1)
    return torch.stack([adv,charge,tol,hit,val,start,bound,norm(grad)],1)


def solve(flat,w,ridge,m,steps=12,smooth=.012,squared=False):
    """Majorize the smoothed norm by its tangent in squared distance.

    All matrices are strictly regularized. Solve each quadratic majorant
    exactly using a Cholesky factorization. Return a certificate computed
    from the final gradient, independent of any convergence assumption.
    """
    H=flat
    G=expand(H,m+1)
    u=H.new_zeros((len(H),m))
    eye=torch.eye(m,device=H.device,dtype=H.dtype)
    for k in range(1 if squared else steps):
        if squared:
            weights=w
        else:
            a=torch.cat((u,torch.ones_like(u[:,:1])),1)
            v=(G@a[:,None,:,None])[...,0]
            sq=(v*a[:,None]).sum(-1).clamp_min(0.)
            weights=w*(sq+smooth**2).rsqrt()
        b=expand((weights[:,None]@flat)[:,0],m+1)
        lhs=b[:,:m,:m]+eye[None]*ridge[:,None]
        factor,info=torch.linalg.cholesky_ex(lhs,check_errors=False)
        u=torch.cholesky_solve(-b[:,:m,m:],factor)[:,:,0]
        u=torch.where((info==0)[:,None],u,torch.full_like(u,float("nan")))
    return u,summary(G,w,u,ridge,smooth)


def nearest(query,train,n,temperature):
    # Monotone adaptation to an empty neighborhood. Keep multiple
    # source states when an extreme query is far outside the library.
    val=query.square().sum(1,keepdim=True)+train.square().sum(1)[None]-2.*query@train.T
    distance,index=val.topk(min(n,len(train)),largest=False,sorted=True)
    v=distance.clamp_min(0.)
    spread=(v[:,min(20,v.size(1)-1):min(20,v.size(1)-1)+1]-v[:,:1]).clamp_min(0.)
    scale=temperature**2+.13*spread
    weights=torch.softmax(-.5*v/scale,1)
    return weights,index,v[:,:1]


def mix(frame,coeff):
    return (coeff[:,None]@frame)[:,0]


def evidence(phi,bank,opt="Model",nn=96,temp=.62,indices=False):
    dist,flat=bank
    if opt=="Fine":temp*=.65
    if opt=="Broad":temp*=1.65
    if opt=="Short":nn=24
    if opt=="Long":nn=224
    w,ix,d=nearest(phi,dist,nn,temp)
    s=w.square().sum(1,keepdim=True)
    out=flat[ix],w,d,s
    return out+(ix,) if indices else out
