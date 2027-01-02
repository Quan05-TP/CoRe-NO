"""Exploratory validation of waveform utility through a frozen reconstructor.

Runs on CPU alongside confirmation on the compute hosts. It never opens
any held-out files, and produces no artifacts used by the primary pipeline.
"""
from pathlib import Path
import time,sys,math,json,os
import numpy as np
import torch
from torch.nn import functional as F
from stage import sha,put
from effects import publish
from phase import basis as surface,forward,NT
from spectral import Resolver,spec,normalize,gram,inverse
from parallax561 import geometry,derivative
from profiles512 import sample,disparity,gradients
from project521 import expand,get_profile,proposals,submit_candidates
from guard517 import Shape
from controller518 import Recalibrate
from distortion520 import Causal
from probe520 import data
from orbit550 import Orbit
from mixture563 import basis,project
from evidence551 import select_model,refine_decision,restore
from ambiguity513 import history
from reliability import transform
from feedback528 import Feedback
from utility566 import TRAIN,FOLD,generated,block,fit,design

ORDER=('mix','independent2','combination','smooth5','echo')
ROOT='image569'
METHODS=('low','wide','constant','evidence','image_blend')
T0=time.monotonic()
def log(*args):print(round(time.monotonic()-T0,2),*args,flush=True)

def sensor(th,x,y,n=320,k=6):
    # Same basis and complex ridge as phase.kernel, with explicit CPU grid.
    u=(torch.arange(256,dtype=torch.float64)+.5-128.)/128.
    a,b=[z.flatten().float() for z in torch.meshgrid(u,u,indexing='ij')]
    d,amp,B=surface(th,a,b,k)
    blocks=[]
    for freq in torch.arange(n).split(32):
        p=torch.polar(amp[:,None],(-2.*math.pi/NT)*d[:,None]*freq[None])
        z=(p[:,:,None]*B[:,None]).flatten(1)
        f=forward(x,z).reshape(len(freq),k,len(x)).transpose(1,2)
        g=f.mH@f
        rhs=f.mH@y[:,freq].T.unsqueeze(-1)
        scale=g.diagonal(dim1=1,dim2=2).real.mean(1)[:,None,None]
        h=torch.linalg.solve(g+.0005*scale*torch.eye(k),rhs)[:,:,0]
        z=B@torch.view_as_real(h.T).contiguous().flatten(1)
        v=p*torch.view_as_complex(z.view(len(B),-1,2))
        blocks.append(torch.view_as_real(v).permute(1,2,0).reshape(-1,len(v)).contiguous())
    return torch.cat(blocks)

def operator(home,task):
    # All calibration inputs are the training prefixes used by calcheck.fit.
    theta=[]
    for j in range(4):
        slot=j+(4 if task=='sm' else 0)
        with np.load(home/'phase'/f'phase{slot}.npz',allow_pickle=False)as f:
            assert list(f['columns'])==list(range(j*8,j*8+8))
            theta.extend(torch.from_numpy(f['theta']).float().unbind())
    def preview(k):
        p=home/'preview'/task/(k+'.npy')
        return torch.from_numpy(np.load(p,mmap_mode='c')[:2048]).float()
    x=preview('pressure').flatten(1)
    y=spec(preview('signal'),320)
    assert x.shape==(2048,65536)and y.shape==(2048,32,320)
    M=torch.empty((20480,65536))
    for j,th in enumerate(theta):
        M[640*j:640*(j+1)].copy_(sensor(th,x[:1536],y[:1536,j]))
        if j%4==3:log('sensors',j+1)
    A,b,w,res=normalize(M,x[1536:],y[1536:],320,0)
    log('calibration',float(res))
    del M,x,y
    t=gram(A)
    log('gram')
    P=inverse(A,t,.04)
    del t
    g=torch.Generator().manual_seed(4121)
    q=torch.randn(12,len(A),generator=g)
    u=q@P
    r=((q-u@A.T)@A-.04*u).norm()/((q@A).norm()+1.e-10)
    assert float(r)<.001,r
    log('ridge',float(r))
    return Resolver(A,P,b,w)

def calibration(home,task,src):
    f=home/'candidate521'/task/'controllers'/'fold4.pt'
    report=json.loads(f.with_suffix('.json').read_bytes())
    assert report['fold']==4 and report['sha256']==sha(f)
    p=torch.load(f,map_location='cpu',weights_only=True)
    first=Recalibrate(p['first']['mu'].shape[1])
    second=Causal(320)
    first.load_state_dict(p['first'],strict=True)
    second.load_state_dict(p['second'],strict=True)
    return (Shape(src[:10000]),first.eval(),second.eval()),get_profile(src,4)

def frozen(home,task,op):
    p=home/'study552_precise551'/(task+'_full-lpd_524957.json')
    r=json.loads(p.read_bytes())
    assert (r['task'],r['bank'],r['arm'],r['seed'],r['steps'])==(task,'precise551','full-lpd',524957,11000)
    pt=p.with_suffix('.pt')
    rec=p.with_suffix('.npz')
    assert sha(pt)==r['weights'] and sha(rec)==r['outputs']
    with np.load(rec,allow_pickle=False)as f:scale=torch.tensor(f['scale']).float()
    assert scale.numel()==1 and scale>0.
    net=Feedback(op,'full-lpd',scale,r['width'],r['depth'])
    net.load_state_dict(torch.load(pt,map_location='cpu',weights_only=True),strict=True)
    return net.eval().to(memory_format=torch.channels_last),r['weights']

def policy(home,task,src):
    geom=basis(torch.tensor(derivative(geometry(home,task),np.zeros(2))))
    rng=torch.Generator().manual_seed(52315)
    H=torch.randn(32,2,generator=rng)
    random=basis(H-project(H.T,geom).T)
    x=src[:10500]
    model=Orbit(x,expand(x),160)
    pieces=[]
    for j,a in enumerate(src[10500:10500+TRAIN].split(192)):
        d,sizes=block(model,geom,random,generated(a,FOLD+j),a)
        pieces.append(d)
        if j%4==0:log('source',j)
    matrix=tuple(torch.cat(z)for z in zip(*pieces))
    rule,n,c=fit(matrix,sizes)
    log('source fit',n,c)
    return rule,geom,random,sizes,c

def change(y,model,predict,gate,filtered):
    rule,q,v,sizes,c=predict
    lo,hi,select,f,s=design(model,q,v,y)
    assert sizes==s
    a=rule(f.double())
    assert torch.allclose(a['constant'],torch.full_like(a['constant'],c))
    # Recompute the complete lower-band branch including structured polish.
    est,cost=model.rank(y)
    winner=select_model(est,cost,model.df)
    assert torch.equal(select,winner==len(model.groups))
    param=refine_decision(model,y,est,winner,model.groups)
    wave=restore(y,param,filtered,gate)
    if select.any():
        base=lo+(filtered-lo)*gate[:,None,None]
        assert disparity(base[select],wave[select]).max()<2.e-4
    diff=(hi-lo)*(1.-gate[:,None,None])*select[:,None,None]
    action=dict(low=torch.zeros_like(gate),wide=torch.ones_like(gate),
                constant=a['constant'].float(),evidence=a['evidence'].float())
    return {k:wave+diff*u[:,None,None]for k,u in action.items()},select,action['evidence']

def reconstruct(net,shared,aux,wave):
    op=net.op
    h=shared.clone()
    h[:,12:16]=history(op,wave).half().float()
    v=op.data(wave)
    outputs=[]
    for a,b,c in zip(h.split(6),aux.split(6),v.split(6)):
        outputs.append(net.compute(a,b,c)[0][0].clamp(0.,1.))
    ans=torch.cat(outputs)
    assert torch.isfinite(ans).all() and torch.isfinite(h).all()
    return h[:,14].clamp(0.,1.),ans

def infer(y,profile,sys,model,net,predict):
    op=net.op
    arr=submit_candidates(profile,y)
    paths,aux=proposals(y,arr,sys)
    assert aux.shape==(len(y),13)
    waves,take,coeff=change(y,model,predict,aux[:,10],paths['filter'])
    h=torch.empty(len(y),20,256,256)
    for start,k in enumerate(('uncal','timing','filter')):
        h[:,4*start:4*start+4]=history(op,paths[k]).half().float()
    for j,t in enumerate(arr['est'].unbind(1)):
        z=transform(y,*(-t).unbind(2))
        h[:,16+j]=(op.data(z)@op.P).reshape(-1,256,256).half().float()
    h[:,12:16].zero_()
    images={}
    images['low']=reconstruct(net,h,aux,waves['low'])
    for k in ('wide','constant','evidence'):
        im=[a.clone() for a in images['low']]
        if take.any():
            q=reconstruct(net,h[take],aux[take],waves[k][take])
            for u,b in zip(im,q):u[take]=b
        images[k]=tuple(im)
    # Output interpolation costs two separate reconstructors at inference.
    images['image_blend']=tuple(torch.lerp(a,b,coeff[:,None,None])for a,b in
                      zip(images['low'],images['wide']))
    return waves,take,images,coeff

def metrics(ref,t,waves,images,mask,coeff):
    ans=[]
    for k in METHODS:
        a,b=images[k]
        out=[disparity(a,t),disparity(b,t),disparity(gradients(b),gradients(t))]
        if k in waves:out.append(disparity(waves[k],ref))
        else:out.append(torch.zeros(len(t)))
        ans.append(torch.stack(out,-1))
    stack=torch.stack(ans,1)
    assert torch.isfinite(stack).all()
    return stack.double(),mask,coeff

def summarize(task,kind,table):
    a,m,c=[torch.cat(u) for u in zip(*table)]
    records=[]
    for name,take in [('all',torch.ones_like(m)),('active',m)]:
        if not take.any():continue
        v=a[take]
        for j,method in enumerate(METHODS):
            x=v[:,j]
            diff=x[:,1]-v[:,0,1]
            e=diff.std()/len(diff)**.5 if len(diff)>1 else None
            records.append(dict(task=task,kind=kind,subset=name,method=method,n=len(diff),
                active=int(m.sum()),wave=float(x[:,3].mean())if j!=4 else '',
                iterative=float(x[:,0].mean()),image=float(x[:,1].mean()),gradient=float(x[:,2].mean()),
                tail=float(x[:,1].quantile(.9)),delta=float(diff.mean()),se=float(e)if e is not None else '',
                improved=int((diff<-1.e-6).sum()),worse=int((diff>1.e-6).sum()),
                policy_mean=float(c[take].mean())))
    return records

@torch.no_grad()
def run(home,task,threads=4):
    assert task in ('sv','sm')and not torch.cuda.is_available()and __debug__
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    dest=home/ROOT
    dest.mkdir(exist_ok=True)
    src=data(home,task,'train')
    z=data(home,task,'val')
    p=home/'cache'/task/'val'/'pressure.npy'
    assert sha(p)==json.loads(p.with_suffix('.json').read_bytes())['sha256']
    pressure=torch.from_numpy(np.load(p,mmap_mode='c'))
    assert len(z)==len(pressure)==1000
    log('ready',task)
    predict=policy(home,task,src)
    # Apply the learned policy to the full training-only Orbit model.
    model=Orbit(src,expand(src),160)
    system,profile=calibration(home,task,src)
    log('models')
    probe=z[256:260]
    aux=submit_candidates(profile,probe)
    buf,stats=proposals(probe,aux,system)
    change(probe,model,predict,stats[:,10],buf['filter'])
    log('routing passed')
    op=operator(home,task)
    net,digest=frozen(home,task,op)
    log('image model',digest)
    rows=[]
    ids=torch.arange(256,512)
    clean=z[ids]
    for kind in ORDER:
        u=(generated(clean,FOLD+17011) if kind=='combination' else
           sample(clean,ids,kind,FOLD+12077))
        matrix=[]
        for j,(x,r,t)in enumerate(zip(u.split(32),clean.split(32),pressure[ids].split(32))):
            wave,mask,images,coef=infer(x,profile,system,model,net,predict)
            matrix.append(metrics(r,t,wave,images,mask,coef))
            log(kind,j,int(mask.sum()))
        new=summarize(task,kind,matrix)
        rows.extend(new)
        publish(dest/(task+'_'+kind+'.csv'),new)
        log('result',task,kind,[round(r['image'],6) for r in new[:len(METHODS)]])
    publish(dest/(task+'.csv'),rows)
    put(dest/(task+'.json'),dict(task=task,weights=digest,constant=predict[-1],
             n=len(ids),sha256=sha(dest/(task+'.csv'))))
    log('done',task)
if __name__=='__main__':run(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]) if len(sys.argv)>3 else 4)
