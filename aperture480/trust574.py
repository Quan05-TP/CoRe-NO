"""Learn where widening receiver correction helps a frozen image model.

Training augmentations and validation only, all on compute-node CPUs.
Both endpoints are reconstructed. This exploratory procedure therefore
requires two evaluations and cannot replace any arm of the locked panel.
"""
from pathlib import Path
import time,sys,os,json,math
import numpy as np
import torch
from torch.nn import functional as F
from stage import sha,put
from effects import publish
from profiles512 import sample,disparity,gradients
from project521 import expand,proposals,submit_candidates
from reliability import transform
from evidence551 import select_model,refine_decision,restore
from ambiguity513 import history
from orbit550 import Orbit
from parallax561 import geometry,derivative
from mixture563 import basis,project
from probe520 import data
from image569 import operator,frozen,calibration,log
from utility566 import design,generated

NGRID=16
ROOT='trust574'
LEARN=('constant','observation','uncertainty','image','joint')
VAL=('mix','independent2','combination','echo','smooth5')
TRAIN_N=576
VALID_N=320
SEED=230574
RIDGE=.025
STEPS=10

def grid(p=256,n=NGRID):
    # Pixel-centred linear interpolation with boundary replication.
    u=(torch.arange(p,dtype=torch.double)+.5)*(n/p)-.5
    a=u.floor().long()
    l=torch.stack((a,a+1),1).clamp(0,n-1)
    w=torch.stack((1-(u-a),u-a),1)
    dest=(n*l[:,None,:,None]+l[None,:,None,:]).reshape(p*p,4)
    mass=(w[:,None,:,None]*w[None,:,None,:]).reshape(p*p,4)
    assert (mass>=0).all()and (mass.sum(1)==1).all()
    return dest,mass

def moments(lo,hi,t,n=NGRID):
    """Per-object sufficient statistics for relative squared image error.

    For a flattened coefficient grid a the error is
    e - 2 h^T a + a^T M a. At most 9 cells interact at any grid point.
    Boundary duplicates contribute to the same entry and must be added.
    """
    assert lo.shape==hi.shape==t.shape and lo.ndim==3 and t.size(1)==t.size(2)
    dest,mass=grid(t.size(1),n)
    norm=t.double().square().sum((1,2))[:,None].clamp_min(1.e-18)
    d=(hi.double()-lo.double()).flatten(1)
    resid=(t.double()-lo.double()).flatten(1)
    e=resid.square().sum(1)/norm[:,0]
    sig=resid*d/norm
    var=d.square()/norm
    b=len(lo)
    h=lo.new_zeros((b,n*n),dtype=torch.double)
    M=lo.new_zeros((b,n*n,9),dtype=torch.double)
    cells=torch.arange(n*n)
    neig=cells[:,None]+torch.tensor([-n-1,-n,-n+1,-1,0,1,n-1,n,n+1])
    for j in range(4):
        index=dest[:,j].contiguous()
        h.index_add_(1,index,sig*mass[:,j])
        for k in range(4):
            delta=dest[:,k]-index
            col=(delta+n*(delta< -1).long()-n*(delta>1).long()+4
                   -3*(delta< -1).long()+3*(delta>1).long())
            assert (col>=0).all()and (col<9).all()
            assert torch.equal(neig[index,col],dest[:,k])
            M.flatten(1).index_add_(1,index*9+col,var*(mass[:,j]*mass[:,k]))
    return e,h,M,neig.clamp(0,n*n-1)

def multiply(M,adj,x):
    assert x.ndim==3 and M.shape[:2]==x.shape[:2]
    return sum(M[:,:,j,None]*x[:,adj[:,j]]for j in range(9))

def sufficient(table,F):
    e,h,M,adj=table
    q=F.double()
    b=(q.transpose(1,2)@h.unsqueeze(-1)).squeeze(-1)
    G=q.transpose(1,2)@multiply(M,adj,q)
    assert torch.allclose(G,G.transpose(1,2),atol=1.e-9,rtol=1.e-8)
    return e,b,G

def solve(e,b,G):
    # Majorize sqrt(z) at each previous positive squared norm. Each
    # weighted quadratic subproblem includes the same feature penalty.
    d=len(b[0])
    theta=torch.zeros(d,dtype=torch.double)
    theta[0]=.5
    penalty=G[:,0,0].mean()*RIDGE/e.mean().sqrt().clamp_min(1.e-6)
    R=torch.ones_like(theta)*penalty
    R[0]=0.
    assert float(penalty)>0.
    def loss(t):
        z=e-2.*(b@t)+((G@t)*t).sum(-1)
        assert z.min()>-1.e-10
        rms=(z.clamp_min(0.)+1.e-12).sqrt()
        return rms,rms.mean()+.5*(R*t.square()).sum()
    initial=float(loss(theta)[1])
    for j in range(STEPS):
        rms,previous=loss(theta)
        scale=1./rms
        mat=(G*scale[:,None,None]).mean(0)
        mat.diagonal().add_(R)
        rhs=(b*scale[:,None]).mean(0)
        theta=torch.linalg.solve(mat,rhs)
        assert float(loss(theta)[1])<=float(previous)+1.e-10
    final=float(loss(theta)[1])
    assert torch.isfinite(theta).all()
    return theta,initial,final

def mapper(x,mu,sd):
    z=((x.double()-mu)/sd).clamp(-4.,4.)
    return torch.cat((torch.ones_like(x[:,:,:1],dtype=torch.double),z,z.square()),2)

def channels(widths):
    a,b,c=widths
    return dict(constant=[],observation=list(range(a)),uncertainty=list(range(a,b)),
                image=list(range(b,c)),joint=list(range(c)))

def basis_features(v,j):
    if j:return v[:,:,j]
    return torch.zeros_like(v[:,:,:1])

def fit_rule(v,widths,table):
    out={}
    e,h,M,adj=table
    for name,j in channels(widths).items():
        if name=='constant':
            G=M.sum((1,2)).reshape(-1,1,1)
            t,initial,final=solve(e,h.sum(1,keepdim=True),G)
            mu=sd=torch.empty(0,dtype=torch.double)
        else:
            x=basis_features(v,j).double()
            mu=x.mean((0,1))
            sd=x.std((0,1)).clamp_min(1.e-5)
            z=mapper(x,mu,sd)
            t,initial,final=solve(*sufficient(table,z))
        log('objective',name,initial,final,len(t))
        out[name]=(t,mu,sd)
    return out

def maps(params,x,widths):
    out={}
    for name,j in channels(widths).items():
        t,mu,sd=params[name]
        if name=='constant':a=t.expand(len(x),NGRID*NGRID)
        else:a=mapper(x[:,:,j],mu,sd)@t
        out[name]=a.clamp(0.,1.).float()
    return out

def render(f,n=256):
    return F.interpolate(f.view(-1,1,NGRID,NGRID),size=(n,n),mode='bilinear',align_corners=False)[:,0]

def check():
    g=torch.Generator().manual_seed(288)
    x,y,t=[torch.rand(9,32,32,dtype=torch.double,generator=g)for _ in range(3)]
    v=torch.randn(9,256,6,dtype=torch.double,generator=g)
    e,h,M,adj=moments(x,y,t)
    b0,b,G=sufficient((e,h,M,adj),v)
    for j in range(4):
        theta=torch.randn(6,dtype=torch.double,generator=g)
        f=render(v@theta,32)
        direct=disparity(x+f*(y-x),t).square()
        expected=b0-2.*(b@theta)+((G@theta)*theta).sum(1)
        assert torch.allclose(direct,expected,atol=1.e-11,rtol=1.e-11)
    params=fit_rule(v,(2,4,6),(e,h,M,adj))
    output=maps(params,v,(2,4,6))
    assert set(output)==set(LEARN)
    assert all(a.isfinite().all()and a.min()>=0 and a.max()<=1 for a in output.values())
    assert output['constant'].std()<.0001
    z=fit_rule(v,(2,4,6),moments(x,y,.73*y+.27*x))
    assert abs(float(z['constant'][0])-.73)<.0001
    print('paired grid objective, linear interpolation, monotone update and constant fixtures passed',flush=True)

def pool(x):
    return F.avg_pool2d(x[:,None],16,16).flatten(1)

def local(img):
    g=img[:,1:,:-1]-img[:,:-1,:-1]
    h=img[:,:-1,1:]-img[:,:-1,:-1]
    return pool(F.pad(.5*(g.square()+h.square()),(0,1,0,1)))

def positive(v):
    return v.clamp_min(1.e-10).log()

def features(wave,ims,gate,raw):
    (lo,l,g,a),(hi,m,h,b)=ims
    f=[c[:,None].expand(-1,256) for c in wave.unbind(1)]
    assert len(f)==5
    f+=[gate[:,None].expand(-1,256)]
    k0=len(f)
    for q in (g,h,a,b):
        f.append(positive(pool(q.exp())))
    f.extend((f[-4]-f[-3],f[-2]-f[-1]))
    k1=len(f)
    for img in (raw,lo,hi,hi-lo,l,m,m-l):
        f.extend((positive(pool(img.square())),positive(local(img))))
    for left,right in ((lo,hi),(l,m)):
        f.extend((positive(local(left))-positive(local(right)),
                  positive(local(left-raw))-positive(local(right-raw))))
    f.append(positive(local(lo-l))-positive(local(hi-m)))
    z=torch.stack(f,2)
    assert torch.isfinite(z).all()
    return z,(k0,k1,len(f))

def endpoints(y,system,profile,model,net,q,v):
    op=net.op
    arr=submit_candidates(profile,y)
    paths,aux=proposals(y,arr,system)
    z,wide,active,f,sizes=design(model,q,v,y)
    # Lower endpoint is the branch chosen by the existing selector. An
    # off-branch example has no decision and contributes zero difference.
    est,cost=model.rank(y)
    winner=select_model(est,cost,model.df)
    assert torch.equal(active,winner==len(model.groups))
    par=refine_decision(model,y,est,winner,model.groups)
    gate=aux[:,10]
    low=restore(y,par,paths['filter'],gate)
    high=low+(wide-z)*active[:,None,None]*(1.-gate)[:,None,None]
    h=torch.zeros(len(y),20,256,256)
    for j,k in enumerate(('uncal','timing','filter')):
        h[:,4*j:4*j+4]=history(op,paths[k]).half().float()
    for j,t in enumerate(arr['est'].unbind(1)):
        a=transform(y,*(-t).unbind(2))
        h[:,16+j]=(op.data(a)@op.P).reshape(-1,256,256).half().float()
    def one(x,ids):
        r=h[ids].clone()
        r[:,12:16]=history(op,x).half().float()
        vals=[]
        for a,b,c in zip(r.split(6),aux[ids].split(6),op.data(x).split(6)):
            vals.append(net.compute(a,b,c)[0])
        p,s,t=[torch.cat(w)for w in zip(*vals)]
        return p.clamp(0.,1.),r[:,14],s,t
    first=one(low,slice(None))
    relevant=active & (gate<1.)
    second=tuple(a.clone()for a in first)
    if relevant.any():
        q=one(high[relevant],relevant)
        for a,b in zip(second,q):a[relevant]=b
    feats,widths=features(f[:,:5],(first,second),gate,h[:,2])
    return first[0],second[0],feats,widths,relevant,first[3],second[3]

def reference(home,task,split):
    assert split in ('train','val')
    p=home/'cache'/task/split/'pressure.npy'
    assert sha(p)==json.loads(p.with_suffix('.json').read_bytes())['sha256']
    return torch.from_numpy(np.load(p,mmap_mode='c'))

def assess(x,y,u,params,widths,t,risk0,risk1,other=None):
    actions=maps(params,u,widths)
    if other:actions['transfer']=maps(other,u,widths)['joint']
    d=actions['joint'].view(-1,16,16)
    actions['shifted']=d.roll((5,7),(1,2)).flatten(1)
    actions['spatial_mean']=d.mean((1,2))[:,None].expand(-1,256)
    actions['inverse_risk']=torch.sigmoid(positive(pool(risk0.exp()))-positive(pool(risk1.exp())))
    one=torch.ones_like(actions['joint'])
    actions.update(low=one*0.,wide=one,midpoint=one*.5)
    # All deployable actions are fixed before evaluation.
    den=t.flatten(1).norm(dim=1).clamp_min(1.e-8)
    result={}
    for k,w in actions.items():
        a=render(w)
        pred=torch.lerp(x,y,a)
        err=(pred-t).flatten(1).norm(dim=1)/den
        ge=disparity(gradients(pred),gradients(t))
        result[k]=torch.stack((err,ge,w.mean(1),w.std(1)),1).double()
    return result

def save_rule(p,params,widths):
    rec={k:[v.tolist()for v in a]for k,a in params.items()}
    put(p,dict(widths=widths,params=rec))

def read_rule(p,widths):
    doc=json.loads(p.read_bytes())
    assert tuple(doc['widths'])==widths
    return {k:[torch.tensor(v,dtype=torch.double)for v in a]for k,a in doc['params'].items()}

def stats(rows,task,kind,active,total):
    out=[]
    for k in rows:
        val,grad,m,s=rows[k].T
        lo=val-rows['low'][:,0]
        hi=val-rows['wide'][:,0]
        base=val-rows['constant'][:,0]
        ist=lambda a:float(a.std()/math.sqrt(len(a)))
        out.append(dict(task=task,kind=kind,method=k,n=total,active=active,relative=float(val.mean()),
            gradient=float(grad.mean()),tail=float(val.quantile(.9)),weight=float(m.mean()),local_sd=float(s.mean()),
            change_low=float(lo.mean()),change_wide=float(hi.mean()),se_wide=ist(hi),
            change_constant=float(base.mean()),se_constant=ist(base),better_wide=int((hi<-1.e-6).sum()),
            worse_wide=int((hi>1.e-6).sum()),better_constant=int((base<-1.e-6).sum()),
            worse_constant=int((base>1.e-6).sum())))
    return out

@torch.no_grad()
def run(home,task,threads=4):
    assert task in ARRAYS and not torch.cuda.is_available() and __debug__
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    check()
    d=home/ROOT
    d.mkdir(exist_ok=True)
    src=data(home,task,'train')
    obs=data(home,task,'val')
    truth=reference(home,task,'train')
    target=reference(home,task,'val')
    net,weights=frozen(home,task,operator(home,task))
    system,profile=calibration(home,task,src)
    q=basis(torch.tensor(derivative(geometry(home,task),np.zeros(2))))
    g=torch.Generator().manual_seed(52315)
    H=torch.randn(32,2,generator=g)
    v=basis(H-project(H.T,q).T)
    model=Orbit(src[:10500],expand(src[:10500]),160)
    ids=torch.arange(13200,13200+TRAIN_N)
    assert len(ids)==TRAIN_N and int(ids[-1])<14000
    parts=[]
    for j,b in enumerate(ids.split(32)):
        p=d/f'{task}_src{j}.npz'
        if not p.exists():
            y=generated(src[b],SEED+j)
            x,z,u,widths,active,*_=endpoints(y,system,profile,model,net,q,v)
            e,h,M,adj=moments(x,z,truth[b])
            with p.with_suffix('.tmp').open('wb')as f:
                np.savez(f,features=u.numpy(),e=e.numpy(),h=h.numpy(),M=M.numpy(),
                         adj=adj.numpy(),widths=widths,active=active.numpy())
            os.replace(p.with_suffix('.tmp'),p)
        with np.load(p,allow_pickle=False)as f:
            parts.append(tuple(torch.from_numpy(f[k])for k in ('features','e','h','M')))
            adj=torch.from_numpy(f['adj'])
            widths=tuple(map(int,f['widths']))
            log('source',task,j,int(f['active'].sum()))
    u,e,h,M=[torch.cat(w) for w in zip(*parts)]
    params=fit_rule(u,widths,(e,h,M,adj))
    save_rule(d/(task+'.json'),params,widths)
    log('policy',task,'ready')
    model=Orbit(src,expand(src),160)
    # Generate the independent validation pairs before reading the other
    # array policy. Only model coefficients cross the geometry boundary.
    ids=torch.arange(512,512+VALID_N)
    for k,kind in enumerate(VAL):
        signals=(generated(obs[ids],SEED+2137)if kind=='combination'else
               sample(obs[ids],ids,kind,SEED+2415))
        pairs=[]
        for j,(a,b)in enumerate(zip(signals.split(32),ids.split(32))):
            p=d/f'{task}_val{k}_{j}.npz'
            if not p.exists():
                x,z,u,widths2,active,g0,g1=endpoints(a,system,profile,model,net,q,v)
                assert widths2==widths
                with p.with_suffix('.tmp').open('wb')as f:
                    np.savez(f,x=x.numpy(),z=z.numpy(),u=u.numpy(),g0=g0.numpy(),g1=g1.numpy(),active=active.numpy())
                os.replace(p.with_suffix('.tmp'),p)
            with np.load(p,allow_pickle=False)as f:
                x,z,u,active,g0,g1=[torch.from_numpy(f[t])for t in ('x','z','u','active','g0','g1')]
                pairs.append(assess(x,z,u,params,widths,target[b],g0,g1))
            if j%4==0:log('validation',task,kind,j)
        log('image',task,kind,[(k,round(float(torch.cat([a[k]for a in pairs])[:,0].mean()),6))
                                  for k in ('low','wide','constant','observation','uncertainty','joint')])
    put(d/(task+'_ready.json'),dict(task=task,weights=weights,policy=sha(d/(task+'.json'))))
    log('ready for transfer',task)

@torch.no_grad()
def transfer(home):
    torch.set_num_threads(4)
    d=home/ROOT
    out=[]
    for task in ARRAYS:
        rec=read_meta(d/(task+'_ready.json'))
        assert sha(d/(task+'.json'))==rec['policy']
    for task in ARRAYS:
        target=reference(home,task,'val')
        widths=tuple(read_meta(d/(task+'.json'))['widths'])
        params=read_rule(d/(task+'.json'),widths)
        other=read_rule(d/(ARRAYS[1-ARRAYS.index(task)]+'.json'),widths)
        ids=torch.arange(512,512+VALID_N)
        for k,kind in enumerate(VAL):
            total=0
            parts=[]
            for j,b in enumerate(ids.split(32)):
                with np.load(d/f'{task}_val{k}_{j}.npz',allow_pickle=False)as f:
                    x,z,u,active,g0,g1=[torch.from_numpy(f[t])for t in ('x','z','u','active','g0','g1')]
                    total+=int(active.sum())
                    parts.append(assess(x,z,u,params,widths,target[b],g0,g1,other))
            rows={k:torch.cat([p[k]for p in parts])for k in parts[0]}
            out.extend(stats(rows,task,kind,total,len(ids)))
            log('transfer',task,kind,[(k,round(float(v[:,0].mean()),6))for k,v in rows.items()])
    assert len(out)==120
    publish(d/'validation.csv',out)

def read_meta(p):return json.loads(p.read_bytes())
ARRAYS=('sv','sm')
if __name__=='__main__':
    if sys.argv[1]=='fixture':
        torch.set_num_threads(2)
        check()
    elif sys.argv[2]=='transfer':transfer(Path(sys.argv[1]))
    else:run(Path(sys.argv[1]),sys.argv[2])
