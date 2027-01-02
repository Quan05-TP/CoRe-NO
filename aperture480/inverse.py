"""Development-only inverse controls. See PLAN480.md for papers and target differences.

These are adaptations. All start from one frozen train-fitted H441 operator.
Primal-dual models additionally query the same measured histories directly.
"""
from pathlib import Path
import sys, math, time
import torch
from torch import nn
from infer60 import bank441, geo434, resolvent438 as r, recover442 as q, test443
from infer60.registry import ar, save
from mechanism import Controlled, features

ARMS=('GR_dir','GR_coord','free','modl','lpd','corrected','primal','hybrid')
SEEDS=(45177,87211)
BUDGETS=(('clock',245.),('steps',5600))

@torch.no_grad()
def sensor(home,x):
    ref=bank441.config(home)['pick']
    op=r.Joint(home,ref['kind'],int(ref['mode']),make_gram=False)
    waves=torch.cat((geo434.load(home)[1],geo434.load(home,'val')[1]))
    s=op.white(r.features(waves)-op.bias)/math.sqrt(op.trace)
    assert s.size(1)==10240
    A=op.M.contiguous()
    err=s[:24]@A-(x[:24,16]+(x[:24,12]@A.T)@A)
    assert err.norm() < .001*(s[:24]@A).norm()
    return A,s

class Dual(nn.Module):
    def __init__(self):
        super().__init__()
        self.block=nn.Sequential(q.conv(16,32),nn.PReLU(32),q.conv(32,32),nn.PReLU(32),q.conv(32,8))
        nn.init.zeros_(self.block[-1].bias)
        nn.init.normal_(self.block[-1].weight,0.,.003)
    def forward(self,s,x,d,prev,state):
        def pack(t):
            return t.view(len(t),32,160,2).permute(0,3,1,2)
        u=torch.cat([pack(t) for t in (s,x,d,prev)]+[state],1)
        return self.block(u.clamp(-8.,8.)).float()

class Iterate(q.Decode):
    def __init__(self,home,key,A,s):
        super().__init__(home,'joint')
        self.key=key
        self.geom=features(self.geom,'coord')
        self.k=4
        self.tied=key=='modl'
        self.parts=nn.ModuleList([q.UNet(24,40,5) for _ in range(1 if self.tied else self.k)])
        self.dual=key in ('lpd','corrected','hybrid')
        if self.dual:
            self.A=A
            self.s=s
            self.scale=s[:2520].square().mean().sqrt().clamp_min(1.e-5)
            self.sensor_net=nn.ModuleList(Dual() for _ in range(self.k))
            self.null=key in ('corrected','hybrid')
        if key=='hybrid':
            self.geometry=q.matrix(home,q.meta(home),'stat')
    def forward(self,x,record=False):
        if self.dual:
            signal=self.s[x[:,17,0].long()]
            previous=torch.zeros_like(signal)
            state=signal.new_zeros(len(signal),8,32,160)
            x=x[:,:17]
        history=((x-self.stats[0])/self.stats[1]).clamp(-10.,10.)
        stat=self.geom.expand(len(x),-1,-1)
        seed=x[:,self.fallback]
        z=seed
        stages=[]
        memory=z.new_zeros(len(x),4,z.size(1))
        for j in range(self.k):
            u=z-x[:,12]
            exact=x[:,14]+self.apply_filter(u,1)-u
            h=exact
            if self.dual:
                sim=z@self.A.T
                d=(signal-sim)/self.scale
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    inc=self.sensor_net[j](signal/self.scale,sim/self.scale,d,previous,state)
                state=(state+inc).clamp(-6.,6.)
                v=state[:,:2].permute(0,2,3,1).reshape(len(x),-1)
                previous=d
                grad=((d+v)*self.scale)@self.A
                h=self.apply_filter(grad,1)/.05 if self.null else grad
            aux=torch.stack([2.*z-.4,8.*(z-seed),16.*exact,16.*h,8.*(z-x[:,5]),8.*(z-x[:,12])],1)
            inp=torch.cat([history,stat,aux.clamp(-8.,8.),memory],1).view(len(x),40,128,128)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                r0=self.parts[0 if self.tied else j](inp.contiguous(memory_format=torch.channels_last))
            proposal=z+.12*r0[:,0]
            memory=(memory+r0[:,1:]).clamp(-5.,5.)
            known=x[:,12]+x[:,14]+self.apply_filter(proposal-x[:,12],1)
            if self.tied:
                z=known
            elif self.key in ('lpd','primal'):
                z=proposal
            else:
                ratio=(memory[:,0]+1.).sigmoid()
                if self.key=='hybrid':
                    ratio=ratio*self.geometry[0]
                z=proposal+ratio*(known-proposal)
            z=z.clamp(-.15,1.15)
            stages.append(z)
        return stages if record else z.clamp(0,1)

def run(root,slot,home):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=True
    t=time.perf_counter()
    x,y,n=q.load(home)
    key=ARMS[slot]
    A=s=None
    if key in ('lpd','corrected','hybrid'):
        A,s=sensor(home,x)
        ids=torch.arange(len(x),device=x.device,dtype=x.dtype)
        x=torch.cat([x,ids[:,None,None].expand(-1,1,x.size(-1))],1)
    torch.cuda.synchronize()
    read=time.perf_counter()-t
    print('loaded',key,read)
    for budget,cap in BUDGETS:
        for seed in SEEDS:
            name=key+'_'+budget
            label=name+'_'+str(seed)
            p=root/(label+'.json')
            if p.exists():
                assert ar.get(p)['sha']==ar.stamp(p.with_suffix('.npz'))
                continue
            t=time.perf_counter()
            torch.manual_seed(seed)
            if key.startswith('GR_'):net=Controlled(home,key)
            elif key=='free':net=q.Decode(home,key)
            else:net=Iterate(home,key,A,s)
            net.cuda().to(memory_format=torch.channels_last)
            torch.cuda.synchronize()
            setup=time.perf_counter()-t
            rec=test443.train(net,x,y,n,seed,int(cap) if budget=='steps' else 0,
                cap if budget=='clock' else 0.,16,label)
            pred,secs=q.test(net,x[n:])
            rel=(pred-y[n:]).norm(dim=1)/y[n:].norm(dim=1)
            sha=save(p.with_suffix('.npz'),relative=rel.cpu().numpy(),prediction=pred.cpu().numpy(),
                     **{k:v.cpu().numpy()for k,v in net.state_dict().items()})
            result=dict(method=name,seed=seed,slot=slot,relative=float(rel.mean()),inference=secs,
                        setup=setup,load=read,sha=sha,**rec)
            ar.put(p,result)
            print('end',result,flush=True)
            del net,pred,rel

if __name__=='__main__':
    run(Path(sys.argv[1]),int(sys.argv[2]),Path.cwd())
