"""Development experiment on learning the value of a waveform correction.

Fit only on paired training interventions. New independent draws on a fixed
validation prefix. Input selection, family and record indices never enter
deployed features. This program is separate from the frozen test pipeline.
"""
from pathlib import Path
import sys,time,math
import numpy as np
import torch
from probe520 import data
from mixture563 import basis,project,profile
from orbit550 import Orbit
from project521 import expand
from parallax561 import derivative,geometry
from evidence551 import select_model
from profiles512 import sample,disparity
from profile546 import refine
from reliability import transform
from effects import publish
from stage import put,sha

MODES=('mix','independent2','clean','smooth5','sector2','smooth2','echo','combination','scrambled')
TRAIN=2688
VALID=256
FOLD=176167
PREFIX='utility566'
NAMES=('low','high','constant','amplitude','evidence','random_axes','geometric','permuted_targets','oracle')

def generated(z,seed):
    # No mixture labels are used. Draw a continuous superposition of
    # structured and unrestricted delay and centered gain innovations.
    g=torch.Generator().manual_seed(seed)
    n=len(z)
    fields=lambda:torch.randn(n,32,generator=g)
    u=lambda:torch.rand(n,1,generator=g)
    def draw():
        s=fields()[:,:4].repeat_interleave(8,1)
        k=int(torch.randint(1,6,(1,),generator=g))
        w=torch.arange(32)[None]*torch.arange(1,k+1)[:,None]*(2*math.pi/32.)
        a=fields()[:,:2*k]@torch.cat((w.sin(),w.cos()))/math.sqrt(k)
        direction=torch.arange(32)[None,:]+torch.randint(0,8,(n,1),generator=g)
        return torch.stack((a,s.gather(1,direction%32),fields()),2)
    p=torch.rand(n,3,generator=g).square()
    p=p/p.norm(dim=1,keepdim=True).clamp_min(1.e-5)
    delay=(draw()*p[:,None]).sum(2)*(.2+3.7*u())
    gain=(draw()*p[:,None]).sum(2)*(.025+.085*u())
    return transform(z,delay,gain-gain.mean(1,keepdim=True))

def controls(z,ids,kind):
    if kind=='combination':return generated(z,FOLD+4548)
    if kind=='scrambled':
        # Move detector labels in the delay profile, not the measurement.
        g=torch.Generator().manual_seed(FOLD+1847)
        perm=torch.randperm(32,generator=g)
        return sample(z[:,perm],ids,'mix',FOLD+451)[:,perm.argsort()]
    return sample(z,ids,kind,FOLD+551)

def projected(x,q):return project(x,q).square().mean(1).sqrt()

def design(model,geom,scrambled,y):
    est,cost=model.rank(y)
    winner=select_model(est,cost,model.df)
    active=winner==len(model.groups)
    # Conditional study of the free path. Both endpoints use that path.
    # The active mask only determines reporting strata.
    u=model.groups[-1]
    low=est[:,-1]
    t,g=low.unbind(-1)
    a,b=refine(model.high,y,u,t,g,5,1.e-5,(1.,1.))
    hi=torch.stack((a,b),-1)
    lo_wave,hi_wave=profile(y,low),profile(y,hi)
    dt,dg=a-t,b-g
    rms=lambda v:v.square().mean(1).sqrt()
    lev=y.abs().square().mean(2).sqrt()
    h=(hi_wave-lo_wave).abs().square().mean((1,2)).sqrt()
    total=y.abs().square().mean((1,2)).sqrt().clamp_min(1.e-10)
    features=[h/total,rms(dt),rms(dg),dt.abs().amax(1),dg.abs().amax(1)]
    sizes=[len(features)]
    J=[[u[0].T for u in model.groups[:2]],[u[1].T for u in model.groups[:2]]]
    features.extend([rms(t),rms(g),rms(a),rms(b),rms(dt-t),rms(dg-g),lev.mean(1),
                     lev.std(1),lev.amax(1),lev.amin(1),total])
    for block in (y,lo_wave,hi_wave):
        for band in (64,160,320):
            features.append(block[:,:,:band].abs().square().mean((1,2)).sqrt()/total)
        features.append(model.test.energy(block).clamp_min(1.).log())
        features.append(model.high.energy(block.to(torch.complex128)).clamp_min(1.).log().float())
    for w in cost.T:features.append(w.log())
    for p,Q in enumerate(J):
        for v in ((t,dt,a) if p==0 else (g,dg,b)):
            features.extend([projected(v,q)for q in Q])
    sizes.append(len(features))
    for G in (scrambled,geom):
        for v in (t,a,dt):
            features.extend((projected(v,G),rms(v-project(v,G))))
        features.extend([((t@G)*(dt@G)).sum(1),((a@G)*(dt@G)).sum(1)])
        sizes.append(len(features))
    f=torch.stack(features,1)
    assert torch.isfinite(f).all()and torch.isfinite(hi_wave).all()
    return lo_wave,hi_wave,active,f,tuple(sizes)

def score_inputs(truth,low,high):
    # Relative squared loss at blend b is L(0) + w*b^2 - 2*r*b.
    target=truth.flatten(1).to(torch.complex128)
    l,h=[a.flatten(1).to(torch.complex128)for a in (low,high)]
    x=h-l
    norm=target.abs().square().sum(1).clamp_min(1.e-18)
    base=(target-l).abs().square().sum(1)/norm
    w=x.abs().square().sum(1)/norm
    r=((target-l)*x.conj()).real.sum(1)/norm
    return base,w,r

def block(model,q,v,inputs,clean):
    assert len(inputs)==len(clean)
    seq=[]
    for y,t in zip(inputs.split(64),clean.split(64)):
        lo,hi,active,f,sizes=design(model,q,v,y)
        a,w,r=score_inputs(t,lo,hi)
        up=disparity(hi,t).double().square()
        assert torch.allclose(a+w-2*r,up,rtol=2.e-5,atol=1.e-7)
        seq.append((f.double(),active,a,w,r))
    return tuple(torch.cat(z)for z in zip(*seq)),sizes

def fit(table,sizes):
    x,act,_,w,r=table
    assert act.sum()>200
    x,w,r=x[act],w[act],r[act]
    avg=w.mean()
    assert avg>0.
    def linear(z,y):
        mu=z.mean(0)
        sd=z.std(0).clamp_min(1.e-6)
        def feat(u):
            h=((u-mu)/sd).clamp(-4.,4.)
            return torch.cat([torch.ones(len(h),1,dtype=h.dtype),h,h.square()],1)
        Z=feat(z)
        H=Z.T@(w[:,None]*Z)
        H.diagonal()[1:].add_(.035*len(w)*avg)
        b=torch.linalg.solve(H,Z.T@y)
        return lambda u:(feat(u)@b).clamp(0.,1.)
    k0,k1,k2,k3=sizes
    assert k3-k2==k2-k1==8
    ranges={'amplitude':list(range(k0)),'evidence':list(range(k1)),
            'random_axes':list(range(k2)),'geometric':list(range(k1))+list(range(k2,k3))}
    ranges['permuted_targets']=ranges['geometric']
    rng=torch.Generator().manual_seed(FOLD+97)
    # Shuffle valid utility labels independently of inputs. Leave weights
    # coupled to features so a norm-only procedure remains competitive.
    perm=torch.randperm(len(x),generator=rng)
    shuffled=(r/w.clamp_min(1.e-16)).clamp(0.,1.)[perm]*w
    models={k:linear(x[:,j],shuffled if k=='permuted_targets'else r)for k,j in ranges.items()}
    constant=(r.sum()/w.sum()).clamp(0.,1.)
    def infer(v):
        a={k:models[k](v[:,j])for k,j in ranges.items()}
        a.update(low=torch.zeros(len(v),dtype=v.dtype),high=torch.ones(len(v),dtype=v.dtype),
                 constant=constant.expand(len(v)))
        return a
    return infer,int(act.sum()),float(constant)

def summarize(task,kind,table,policy):
    x,active,base,w,r=table
    actions=policy(x)
    actions['oracle']=(r/w.clamp_min(1.e-18)).clamp(0.,1.)
    e=lambda a:(base+w*a.square()-2.*r*a).clamp_min(0.).sqrt()
    default=e(actions['low'])
    assert (e(actions['oracle'])<=default+1.e-9).all()
    out=[]
    for tag,take in (('selected',active),('all_free',torch.ones_like(active))):
        if not take.any():continue
        for method in NAMES:
            b=actions[method]
            err=e(b)[take]
            assert torch.isfinite(err).all()
            out.append(dict(task=task,kind=kind,stratum=tag,method=method,n=int(take.sum()),
                mean=float(err.mean()),rms=float(err.square().mean().sqrt()),p90=float(err.quantile(.9)),
                mean_weight=float(b[take].mean()),better=int((err<default[take]-1.e-6).sum()),
                worse=int((err>default[take]+1.e-6).sum())))
    return out

def experiment(home,task):
    assert __debug__ and task in ('sv','sm')
    torch.set_num_threads(4)
    t0=time.monotonic()
    dest=home/PREFIX
    dest.mkdir(exist_ok=True)
    z=data(home,task,'train')
    x=z[:10500]
    val=data(home,task,'val')[:VALID]
    assert len(val)==VALID
    geom=basis(torch.tensor(derivative(geometry(home,task),np.zeros(2))))
    rng=torch.Generator().manual_seed(52315)
    H=torch.randn(32,2,generator=rng)
    random=basis(H-project(H.T,geom).T)
    model=Orbit(x,expand(x),160)
    print('source',task,round(time.monotonic()-t0,2),flush=True)
    train=z[10500:10500+TRAIN]
    assert len(train)==TRAIN
    pieces=[]
    for j,a in enumerate(train.split(192)):
        d,sizes=block(model,geom,random,generated(a,FOLD+j),a)
        pieces.append(d)
        print('source block',task,j,int(d[1].sum()),round(time.monotonic()-t0,2),flush=True)
    matrix=tuple(torch.cat(q)for q in zip(*pieces))
    policy,n,c=fit(matrix,sizes)
    summary=[]
    print('fit',task,n,c,flush=True)
    for kind in MODES:
        inp=controls(val,torch.arange(len(val)),kind)
        q,shape=block(model,geom,random,inp,val)
        assert shape==sizes
        stats=summarize(task,kind,q,policy)
        summary+=stats
        print('probe',task,kind,int(q[1].sum()),*[round(r['mean'],6)for r in stats if r['stratum']=='selected'],
              round(time.monotonic()-t0,2),flush=True)
    publish(dest/(task+'.csv'),summary)
    put(dest/(task+'.json'),dict(rows=len(summary),task=task,active=n,train=len(train),
         sizes=list(sizes),constant=c,sha256=sha(dest/(task+'.csv'))))
    print('done',task,len(summary),flush=True)

if __name__=='__main__':experiment(Path(sys.argv[1]),sys.argv[2])
