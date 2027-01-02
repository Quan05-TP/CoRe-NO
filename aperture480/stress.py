"""Held-out development perturbations. Strictly validation-only.

One shard per timing challenge. Each computes all frozen paired solutions.
No injected parameter is supplied to the inverse or the decoder.
"""
from pathlib import Path
import sys,time,math
import numpy as np
import torch
from infer60 import geo434 as geo,bank441 as bank, resolvent438 as r,recover442 as q
from infer60.registry import ar,save
from tangent import Operator,prepare,attach_ids,SEEDS,ARMS,tangent

TESTS=('identity','sector05','sector2','smooth2','smooth5','independent2','gain','mixed')
def shift(y,dt,gain):
    w=torch.arange(1025,device=y.device)*(-2.*math.pi/2048.)
    phase=torch.polar(gain.unsqueeze(2).expand(-1,-1,1025),w*dt.unsqueeze(2))
    return torch.fft.irfft(torch.fft.rfft(y,n=2048)*phase,n=2048)[...,:1800]

def perturb(y,mode):
    gen=torch.Generator(device=y.device).manual_seed(82433)
    def noise(n):return torch.randn(len(y),n,device=y.device,generator=gen).clamp(-2.5,2.5)
    def sectors():return noise(4).repeat_interleave(8,1)
    dt=sectors()
    logg=sectors()
    if mode.startswith('smooth') or mode=='mixed':
        theta=torch.arange(32,device=y.device)*2.*math.pi/32.
        h=theta[None]*torch.arange(1,4,device=y.device)[:,None]
        basis=torch.cat([h.cos(),h.sin()],0)/math.sqrt(3.)
        dt=noise(6)@basis
    elif mode=='independent2':dt=noise(32)
    dt*=dict(identity=0.,sector05=.5,sector2=2.,smooth2=2.,smooth5=5.,
             independent2=2.,gain=0.,mixed=2.)[mode]
    logg*=.10 if mode in ('gain','mixed') else 0.
    if mode=='identity':return y,dt,logg
    return shift(y,dt,logg.exp()),dt,logg

def correct(op,B,y):
    # Nonlinear refinement by a sequence of damped Schur solves. Timing in
    # sample units, log gain dimensionless. Restriction is sector-wise.
    tt=torch.zeros_like(y[...,0])
    gg=tt.clone()
    Y=y
    for _ in range(3):
        zz=[]
        for batch in Y.split(24):
            s=r.features(batch)
            v=op.white(s-op.bias)/math.sqrt(op.trace)
            J=tangent(s)
            J=op.white(J.flatten(0,1)).view_as(J)/math.sqrt(op.trace)
            scale=J.norm(dim=2,keepdim=True).clamp_min(1.e-7)
            t=J/scale
            H=(t.flatten(0,1)@op.M).view(len(s),8,-1)
            V=((H.flatten(0,1)@B)/.05).view_as(H)
            mat=t@t.transpose(1,2)-V@H.transpose(1,2)
            cross=t@v.unsqueeze(2)-V@(v@op.M).unsqueeze(2)
            Q=.5*(mat+mat.transpose(1,2))+.01*torch.eye(8,device=y.device)
            delta=(torch.linalg.solve(Q,cross)/scale)[:,:,0]
            zz.append(delta)
        delta=torch.cat(zz).repeat_interleave(8,1)
        tt=(tt+.8*delta[:,:32].clamp(-2.,2.)).clamp(-6.,6.)
        # An unknown scalar gain is confounded with pressure scale. Only
        # relative receiver gains can be adjusted with this statistic.
        lg=delta[:,32:]
        gg=(gg+.8*(lg-lg.mean(1,keepdim=True)).clamp(-.1,.1)).clamp(-.25,.25)
        Y=shift(y,-tt,(-gg).exp())
    return Y,tt,gg

def loadstate(net,folder,name,seed):
    p=folder/(name+'_'+str(seed)+'.npz')
    assert ar.stamp(p)==ar.get(p.with_suffix('.json'))['sha']
    with np.load(p,allow_pickle=False)as st:
        net.load_state_dict({k:torch.from_numpy(st[k]) for k in net.state_dict()})
        return st['relative']

@torch.no_grad()
def run(root,slot,home):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=True
    mode=TESTS[slot]
    truth,y=geo.load(home,'val')
    truth=truth.flatten(1)
    Y,dt,lg=perturb(y,mode)
    start=time.monotonic()
    proc=bank.Prepare(home)
    corrected,tt,gg=correct(proc.m,proc.B[.05],Y)
    print('delay rms',float(dt.square().mean().sqrt()),float((tt-dt).square().mean().sqrt()))
    x=attach_ids(proc.process(Y))
    xc=attach_ids(proc.process(corrected))
    print('features',mode,time.monotonic()-start)
    del proc
    values={}
    records=[]
    full={}
    for name in ARMS[:-1]:
        net=Operator(home,name).cuda().to(memory_format=torch.channels_last)
        spec=name if name in ('clock','penalty') else 'full'
        if spec not in full:
            calib=prepare(home,False,net.B[1],name)
            net.attach(*calib)
            std=net.standard
            del calib
            full[spec]=(prepare(home,False,net.B[1],name,Y),std)
        P,std=full[spec]
        net.attach(*P,standard=std)
        for seed in SEEDS:
            base=loadstate(net,root.parent/'tangent',name,seed)
            for k,z in [(name,x)]+([('corrected_reference',xc)]if name=='reference' else []):
                pred,elapsed=q.test(net,z)
                err=((pred-truth).norm(dim=1)/truth.norm(dim=1)).cpu().numpy()
                values[k+'_'+str(seed)]=err
                row=dict(method=k,seed=seed,challenge=mode,relative=float(err.mean()),inference=elapsed)
                if mode=='identity' and k==name:row['identical_max']=float(np.max(np.abs(err-base)))
                records.append(row)
                print(k,seed,round(row['relative'],6),row.get('identical_max',''),flush=True)
        del net
    values['timing']=dt.cpu().numpy()
    values['estimated_timing']=tt.cpu().numpy()
    values['gain']=lg.cpu().numpy()
    values['estimated_gain']=gg.cpu().numpy()
    sha=save(root/(mode+'.npz'),**values)
    ar.put(root/(mode+'.json'),dict(sha=sha,records=records,elapsed=time.monotonic()-start))
    print('done',mode,time.monotonic()-start)

if __name__=='__main__':
    run(Path(sys.argv[1]),int(sys.argv[2]),Path.cwd())
