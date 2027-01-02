"""Recoverable corrections selected by cross-band evidence and local geometry.

Fits a profile over candidate admissible drift fields. No injected parameter
or regime is passed to solve_profiles. Source data must be from training only.
"""
import math,time,sys,json
from pathlib import Path
import numpy as np
import torch
from stage import put,sha
from spectral import spec,real,tick
from closure import Precision,solve
from reliability import drift,transform

def spectra(path,n,task,split):
    d=path/'cache'/task/split
    f=d/'signal.npy'
    assert (d/'signal.json').is_file()
    assert sha(f)==json.loads((d/'signal.json').read_text())['sha256']
    y=torch.from_numpy(np.load(f,mmap_mode='c')).cuda()
    return spec(y,n)

def precision_models(y,freqs=(12,22,38,56),strength=.000005):
    return [Precision(y,n,strength) for n in freqs]

def candidates(models,y,pen,jac):
    opts=[]
    zero=torch.zeros_like(y[:,:,0].real)
    opts.append((zero,zero))
    for mode in ('piece','slow','free'):
        _,dt,dg=solve(models,y,mode,pen,jac,4)
        opts.append((dt,dg))
    return torch.stack([torch.stack(v,dim=2)for v in opts],dim=1)

def infer_score(evidence,y,est):
    tt,gg=est.unbind(3)
    a=transform(y[:,None],-tt,-gg)
    q=evidence.energy(a.flatten(0,1)).reshape(tt.shape[:2])
    return q

def apply(y,est,score,amount=1.):
    weight=(-score*amount).softmax(1)
    dt,dg=(est*weight[:,:,None,None]).sum(1).unbind(2)
    return transform(y,-dt,-dg),dt,dg,weight

def decision(cost,est,penalty):
    # A deliberately simple Occam penalty. A fully free field should be
    # selected only if its evidence gain offsets its extra parameters.
    dim=cost.new_tensor([0.,7.,23.,63.])
    # Scale likelihood by clean input energy per retained real component.
    return cost+penalty*dim[None]

@torch.no_grad()
def run(root,slot):
    task='sv' if slot<4 else 'sm'
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    j=slot%4
    start=tick()
    for k in range(500):
        if all((root.parent/'cache'/task/s/'signal.json').is_file()for s in ('train','val')):break
        time.sleep(4)
    Y=spectra(root.parent,128,task,'train')
    assert len(Y)==14000
    src=spectra(root.parent,128,task,'val')
    assert len(src)==1000
    print('loaded',task,slot,tick()-start,flush=True)
    strengths=(.0000002,.000005,.00005,.000005)
    strength=strengths[j]
    # Estimate on the first source block and compare scores on a different
    # source fit. The scoring channel includes additional spectral bins.
    models=precision_models(Y[:9500],strength=strength)
    evidence=Precision(Y[9500:],64,.00001)
    scale=evidence.energy(Y[:1500]).mean()/(64*32*2)
    print('precision',task,slot,float(scale),flush=True)
    rows=[]
    for kind in ('clean','sector2','smooth2','independent2','smooth5'):
        idx=torch.arange(len(src),device=src.device)
        z,dt,dg=drift(src,idx,kind,106581)
        for weight in (.05,1.,8.):
            tm=tick()
            pack=[]
            for batch in z.split(80):
                est=candidates(models,batch,(weight,weight),'gn' if j!=3 else 'exact')
                costs=infer_score(evidence,batch,est)/scale
                pack.append((est,costs))
            estimates,costs=[torch.cat(k,0)for k in zip(*pack)]
            assert torch.isfinite(estimates).all() and torch.isfinite(costs).all()
            for penalty in (0.,2.,10.,50.,200.):
                score=decision(costs,estimates,penalty)
                a,pt,pg,wt=apply(z,estimates,score,.2)
                rel=lambda v:float(((v-src).flatten(1).norm(dim=1)/src.flatten(1).norm(dim=1)).mean())
                rms=lambda v:float(v.square().mean().sqrt())
                rec=dict(task=task,slot=slot,kind=kind,weight=weight,penalty=penalty,strength=strength,
                    relative=rel(a),identity=rel(z),delay=rms(pt-dt),gain=rms(pg-dg),
                    counts=torch.bincount(wt.argmax(1),minlength=4).tolist(),seconds=tick()-tm)
                rows.append(rec)
            print(kind,weight,[(round(q['relative'],5),round(q['delay'],4),q['counts']) for q in rows[-5:]],round(tick()-tm,2),flush=True)
    put(root/f'r{slot}.json',dict(task=task,rows=rows,wall=tick()-start))
    print('done',slot,tick()-start,flush=True)

if __name__=='__main__':run(Path(sys.argv[1]),int(sys.argv[2]))
