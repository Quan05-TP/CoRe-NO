"""Validation-only location and amplitude diagnosis on frozen predictors.

First-order error attribution and attainable target-informed reductions.
A fitted translation is a diagnostic statistic and never an input, output,
score for ranking models, or a revised prediction in the test experiment.
"""
import sys,math,json
from pathlib import Path
import torch
import numpy as np
from spectral import tick
from calcheck import fit
from batched540 import inputs,bind,predict,shared_net
from blind529 import load_verified
from fit522 import select,targets,setting,REGIMES,NF
from stage import put,sha
from effects import publish
from assessment514 import general

TESTS=(('benefit2','auto',241789),('benefit1','mixing',241789),
       ('benefit3','lpd',241789),('feed1','full-lpd',494217))

def shift(x,d):
    # Orthogonal periodic translations away from the Nyquist line. Discard
    # only the imaginary part at the self-conjugate bins after translation.
    m=x.size(-1)
    assert x.ndim==3 and x.size(-2)==m and d.shape==(len(x),2)
    w=2*math.pi*torch.fft.fftfreq(m,device=x.device,dtype=x.dtype)
    phase=d[:,0,None,None]*w[None,:,None]+d[:,1,None,None]*w[None,None,:]
    return torch.fft.ifft2(torch.fft.fft2(x)*torch.exp(-1j*phase)).real

def dot(x,y):return (x*y).sum((1,2))

def amp(x,y):
    a=dot(x,y)/dot(x,x).clamp_min(1.e-16)
    return (x*a.clamp_min(0.)[:,None,None]-y).flatten(1).norm(dim=1)

def locate(p,y):
    p=p.double().clamp(0.,1.)
    y=y.double()
    err=y-p
    dp=torch.stack((p,(p.roll(1,1)-p.roll(-1,1))*.5,
                       (p.roll(1,2)-p.roll(-1,2))*.5),1).flatten(2)
    rhs=dp@err.flatten(1)[:,:,None]
    G=dp@dp.mT
    coeff=torch.linalg.solve(G+torch.eye(3,device=p.device,dtype=p.dtype)*1.e-10,rhs)
    unit=y.flatten(1).norm(dim=1).clamp_min(1.e-10)
    raw=err.flatten(1).norm(dim=1)/unit
    lin=(err.flatten(1)-(dp.mT@coeff)[:,:,0]).norm(dim=1)/unit
    gain=amp(p,y)/unit
    delta=coeff[:,1:,0].clamp(-2.,2.)
    px=torch.nn.functional.pad(p,(16,)*4)
    best=gain
    chosen=torch.zeros_like(delta)
    for amount in (.6,1.,1.5):
        pos=delta*amount
        v=shift(px,pos)[:,16:-16,16:-16]
        a=amp(v,y)/unit
        chosen=torch.where((a<best)[:,None],pos,chosen)
        best=torch.minimum(best,a)
    assert (best<=gain+1.e-8).all()and (gain<=raw+1.e-8).all()and (lin<=gain+1.e-8).all()
    return dict(relative=raw,linear=lin,gain_only=gain,with_location=best,
                tangent_fraction=(1.-lin.square()/raw.square().clamp_min(1.e-15)).clamp(0.,1.),
                gain_drop=raw-gain,translation_drop=gain-best,dy=chosen[:,0],dx=chosen[:,1],
                distance=chosen.norm(dim=1))

@torch.no_grad()
def calibration(home,task,op):
    # Global translation vs a subspace of receiver delays.
    # The image derivative is evaluated by a paired pixel difference.
    # Restrict the diagnosis to a training suffix outside the operator fit.
    x=targets(home,task,'train')[-256:].contiguous()
    signal=lambda a:torch.view_as_complex((a.flatten(1)@op.A.T).contiguous().view(len(a),32,NF,2)).to(torch.complex128)
    y=signal(x)
    omega=-2j*math.pi*torch.arange(NF,device=x.device,dtype=torch.float64)/2030.
    J=omega*y
    ids=range(4)if task=='sv' else range(4,8)
    q=torch.from_numpy(np.concatenate([np.load(home/'phase'/f'phase{i}.npz')['theta']for i in ids])).to(x.device,torch.float64)
    U=torch.stack([q[:,0].cos(),q[:,0].sin()],1)*q[:,1:2]/128.
    result=[]
    for axis in (1,2):
        dx=signal((x.roll(1,axis)-x.roll(-1,axis))*.5)
        for cutoff in (48,128,320):
            d,j=dx[:,:,:cutoff],J[:,:,:cutoff]
            energy=d.abs().square().sum((1,2)).clamp_min(1.e-16)
            norm=j.abs().square().sum(-1)
            cross=(d*j.conj()).real.sum(-1)
            G=U.T@(norm[:,:,None]*U)
            gain=torch.linalg.solve(G+1.e-14*torch.eye(2,device=x.device),(cross@U).unsqueeze(2))[:,:,0]
            for method,dt in (('field',cross/norm.clamp_min(1.e-14)),('dipole',gain@U.T),
                              ('geometric',U[:,axis-1].expand(len(x),-1))):
                ratio=(d-j*dt[:,:,None]).abs().square().sum((1,2))/energy
                assert torch.isfinite(ratio).all()
                result.append(dict(task=task,model=method,axis=axis,n=len(x),frequencies=cutoff,
                        remaining=float(ratio.mean()),median=float(ratio.median()),min=float(ratio.min()),
                        max=float(ratio.max()),sensor_condition=float(torch.linalg.cond(U))))
    return result

def test():
    torch.manual_seed(124628)
    m=64
    p=torch.rand(5,m,m,dtype=torch.double)*.5
    r=locate(p,p)
    assert r['relative'].max()<1.e-10 and r['distance'].max()==0.
    r=locate(p,.7*p)
    assert r['gain_only'].max()<1.e-10
    idx=torch.arange(m,dtype=torch.double)-m//2
    obj=torch.exp(-.01*(idx[:,None].square()+idx[None].square()))[None]
    offset=torch.tensor([[.38,-.63]],dtype=obj.dtype)
    r=locate(obj,shift(obj,offset))
    assert (r['dy']-.38).abs()<.02 and (r['dx']+.63).abs()<.02
    assert r['with_location'].mean()<.03*r['relative'].mean()
    print('location invariants OK',flush=True)

@torch.no_grad()
def run(folder,slot):
    setting()
    start=tick()
    task='sv' if slot<4 else 'sm'
    home=folder.parent
    path,arm,seed=TESTS[slot%4]
    rec,cfg=load_verified(home/path,f'{task}_{arm}_{seed}')
    op=fit(home,task,NF,.04,0)[0] if arm in ('lpd','full-lpd') else None
    if slot%4==3:publish(folder/(task+'_transfer.csv'),calibration(home,task,op))
    net=shared_net(home,task,rec,cfg,op)
    cache=select(home,task,'candidate521')
    y=targets(home,task,'val')
    rows=[]
    with np.load(cfg.with_suffix('.npz')) as f:
        for kind in REGIMES:
            h,v,m,_=inputs(cache,kind,'val',len(y))
            x=bind(h,v,m,arm)
            pred,risk,elapsed=predict(net,x)
            vals=[locate(p,z) for p,z in zip(pred.split(48),y.split(48))]
            stats={k:torch.cat([q[k] for q in vals])for k in vals[0]}
            dev=torch.from_numpy(f[kind+'__relative']).to(pred.device)
            same=(dev-stats['relative']).abs()
            assert same.mean()<.00001 and same.max()<.0002,(same.mean(),same.max())
            row=dict(task=task,arm=arm,kind=kind,n=len(y),max_check=float(same.max()),inference=elapsed)
            row.update({k:float(t.mean())for k,t in stats.items()})
            rows.append(row)
            print('verified',task,arm,kind,round(row['relative'],6),round(row['with_location'],6),flush=True)
            del h,v,m,x,pred,risk
    p=folder/f'slot{slot}.csv'
    publish(p,rows)
    put(folder/f'slot{slot}.json',dict(task=task,digest=sha(p),elapsed=tick()-start))
    print('complete',slot,round(tick()-start,2),flush=True)

if __name__=='__main__':
    if sys.argv[1]=='test':test()
    else:run(Path(sys.argv[1]),int(sys.argv[2]))
