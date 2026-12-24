"""Fit a conditional transfer of small exterior changes.

A quartet is available to the training objective only. For each of its
four singletons the network must (a) infer how far it is from the
unobserved quartet center, (b) roll this displacement into a response,
and (c) use the same conditional map to transport the other observed
secants in the quartet. At deployment all three quantities, including
the unperturbed response, have to be inferred from a single history.
"""
from pathlib import Path
import hashlib,os,sys,time,json,subprocess
import numpy as np
import torch
from torch import nn
from continuum25 import practice as P, channels as C, packed as L
BASE="355db465bff147e6b0601f64bb1fb00dd23686fdd4fd1eaf65793325f48fedd5"
DEV="edfcf45fb48f9883498e67d61ae437e0f49596723176ed21ecf83407bedba20c"
MODES=("Twelve","Thermal1Now","Twelve","Thermal1Now",
       "Twelve","Thermal1Now","Twelve","Thermal1Now")
ARMS=("Secant","Denoise","NoMap","Weak","NoPair","Direct","NoTeacher","NoCenter",
      "Coupled","Motion","Amplify","Static","Scale","Demean","Ratio","Strong",
      "Pencil","Gated","NoGauge","Residual","OnlyMap","Unscaled","Raw","NoAux")
STEPS=32768
BATCH=128
SCAN=(1024,4096,8192,12288,16384,24576,32768)
standard=C.objective


def prepare(x):
    return x


def metric(data):
    # Two whitening operators, for absolute histories and for departures
    # from a shared start. Both frozen and trained on the study set only.
    m=torch.zeros((2,75,75),device=data[0].device,dtype=torch.float64)
    n=0
    for u in data:
        for v in u[:65536].split(4096):
            h=v[:,:,:75].double()
            a=h-h.mean(-1,keepdim=True)
            r=h-h.mean(1,keepdim=True)
            z=torch.stack((a,r),0).flatten(1,2)
            m.add_(z.transpose(1,2)@z)
            n+=z.shape[1]
    s,w=torch.linalg.eigh(m/n)
    scale=(s.sum(-1,keepdim=True)/75.).clamp_min(1.e-8)
    return ((w*(s.clamp_min(0.)+.008*scale).rsqrt().unsqueeze(-2))@w.transpose(1,2)).float()


def contrasts(x):
    return C.contrast(x).reshape(3,-1,4,x.shape[-1])


def changes(mode):
    loc=P.I.sites()[P.I.arrays()[mode]]
    # Innovation relative to the latest *other* reading at that
    # location. Singletons get an exactly zero difference.
    mat=np.zeros((75,75))
    ticks=[]
    for a,(i,j,t)in enumerate(loc):
        k=np.where((loc[:,0]==i)&(loc[:,1]==j)&(loc[:,2]>t))[0]
        if len(k):
            b=k[np.argmin(loc[k,2])]
            lag=abs(t-loc[b,2])
            mat[a,a]=-1./np.sqrt(lag)
            mat[b,a]=1./np.sqrt(lag)
            ticks.append(lag)
    return mat


class Chart(nn.Module):
    def __init__(self,scheme,mode,w,d=448,k=512):
        super().__init__()
        self.scheme=scheme
        self.register_buffer('white',w)
        self.register_buffer('diff',torch.tensor(changes(mode),dtype=torch.float32))
        self.register_buffer('core',torch.from_numpy(P.I.CORE.copy()))
        self.trunk=nn.Sequential(nn.Linear(240,d),*(C.Unit(d)for _ in range(3)),nn.LayerNorm(d))
        self.delta=nn.Sequential(nn.Linear(d,d),nn.SiLU(),nn.Linear(d,75))
        self.common=nn.Sequential(nn.Linear(d+80,d),C.Unit(d),nn.LayerNorm(d))
        self.base=nn.Sequential(nn.Linear(d,k*2),nn.SiLU(),nn.Linear(k*2,160))
        self.read=nn.Linear(75,k,bias=False)
        self.control=nn.Linear(d,k*2)
        self.bank=nn.Linear(k,160,bias=False)
        self.probe=nn.Sequential(nn.Linear(d+64,224),nn.SiLU(),nn.Linear(224,9))

    def features(self,x):
        name=self.scheme
        m=x.mean(1,keepdim=True)
        h=x-m
        a=x@self.diff
        # The latest displacement at the eight pilot pairs measures
        # fast changes. The full matrix includes slower innovations.
        fast=x[:,:8]-x[:,8:16]
        norm=lambda z,e:(z.square().mean(1,keepdim=True)+e).sqrt()
        f=norm(fast,1.e-6)
        b=norm(a,1.e-6)
        s=norm(h,2.5e-5)
        xt=h@self.white[0]
        phase=torch.cat([2.*m,torch.tanh(8.*m-2.),torch.log(20.*s),
                         torch.log(f/s),torch.log(b/s),torch.log(35.*b),f/s],1)
        if name=='Demean':
            phase=phase*0.
        if name=='Raw':
            xt=10.*h
        z=torch.cat([h/s,xt,a/b,fast/f,phase],1)
        amp=s*0.+1.
        if name=='Motion':
            amp=36.*b
        if name=='Scale':
            amp=13.*s
        if name=='Ratio':
            amp=32.*torch.sqrt(.7*b.square()+.3*f.square()+.003*s.square())
        if name=='Gated':
            # Bound |prediction| for vanishing temporal increments.
            amp=b/(.012+b)
        return z,amp

    def forward(self,x):
        name=self.scheme
        z,amp=self.features(x)
        h=self.trunk(z)
        disp=self.delta(h)
        if name=='NoGauge':
            disp=disp*0.+z[:,:75]
        common=h if name!='Pencil' else h.detach()
        shift=disp if name!='NoCenter' else disp*0.
        g=self.common(torch.cat([common,shift,z[:,-5:]],1))
        b=self.base(g)
        c=self.control(g)
        a,d=c.chunk(2,1)
        w=(a+.25)*torch.sigmoid(d)
        if name=='Static':
            w=w*0.+1.
        r=self.bank(self.read(disp)*w)
        if name in ('Denoise','Direct','OnlyMap'):
            r=r*0.
        if name=='Residual':
            r=.35*r
        p=(b+r)*amp
        def status(v):
            return v.detach().index_select(1,self.core)
        u,t=status(p),status(r*amp)
        score=self.probe(torch.cat([g.detach(),u,u.abs(),t,t.abs()],1))
        # Keep unobserved labels and all cross-row computations out
        # of the prediction graph, including the probability forecast.
        v=torch.cat((score,x,amp,disp,b*amp,r*amp,w),1)
        return p,v


def loss(p,y,q,net,pair=True):
    name=net.scheme
    basic=standard(p,y,q[:,:6],net,pair=False)
    probe,x,amp,disp,b,r,w=q.split((9,75,1,75,160,160,q.shape[1]-480),1)
    c=net.core
    def fields(x):
        u=x.reshape(-1,4,x.shape[-1])
        return u,u.mean(1,keepdim=True)
    xt,xc=fields(x)
    yt,yc=fields(y)
    # Full column rank on the observation space. Calibration uses no
    # test siblings. Only the labels below depend on other rows.
    true=(xt-xc).flatten(0,1)@net.white[1]
    dr=(yt-yc).flatten(0,1)
    def risk(pred,target,floor):
        # Conditional quality at the core plus the response profile
        # between the walls. Normalize each family independently.
        def power(z):
            v=z.reshape(3,-1,4,z.shape[-1])
            return v.square().mean((1,3))
        def score(k):
            t=target if k is None else target.index_select(-1,k)
            z=pred if k is None else pred.index_select(-1,k)
            return power(z-t)/power(t).clamp_min(floor)
        return score(c)+.20*score(None)
    # All three Hadamard directions. Each singleton must transport
    # all three actual difference vectors, including other siblings.
    # This identifies a tangent with no assumption of an observed zero.
    hx=C.contrast(x)@net.white[1]
    hy=C.contrast(y)
    target=hy[:,None,1:].expand(-1,4,-1,-1)
    u=net.read(hx[:,1:])[:,None]
    control=w.reshape(-1,4,1,w.shape[-1])
    mapped=net.bank(u*control)*amp.reshape(-1,4,1,1)
    pad=lambda h:nn.functional.pad(h,(0,0,0,1)).flatten(0,1)
    err=risk(contrasts(p),contrasts(y),.0001)
    relative=err[:,1:].mean()
    teacher=risk(pad(mapped),pad(target),.0001)[:,:3].mean()
    # Single-record supervision of the background split.
    center=(b-y+dr).index_select(1,c)
    stable=(center.square().mean(1)+.001).sqrt().mean()
    response=risk(r,dr,.0002).mean()
    white=nn.functional.smooth_l1_loss(disp,true,beta=.4)
    # A response success forecast, plus separate direction and
    # magnitude events. These auxiliary scores never attenuate the
    # primary prediction in this experiment.
    u=r.detach().index_select(1,c)
    ref=dr.index_select(1,c)
    e=(u-ref).square().mean(1)
    scale=ref.square().mean(1)
    events=torch.stack([e<scale,(u*ref).sum(1)>0.,e<.5*scale],1)
    assess=nn.functional.binary_cross_entropy_with_logits(probe[:,6:9],events.float())
    a=.092
    z=.093
    j=.047
    v=.092
    t=.052
    if name=='Direct':
        a=z=j=v=t=0.
    if name=='Denoise':
        z=j=0.
    if name=='OnlyMap':
        j=0.
    if name=='NoMap':
        z=j=v=t=0.
    if name=='Weak':
        a=.023
    if name=='Strong':
        a=.245
    if name=='NoPair':
        a=0.
    if name=='Coupled':
        a=.048
        j=.125
    if name=='Amplify':
        z=.27
        j=.15
    if name=='NoAux':
        v=t=0.
    if name=='NoTeacher':
        z=0.
    if name=='Unscaled':
        a=0.
        basic=standard(p,y,q[:,:6],net,pair=True,coefficient=.15)
    return basic+a*relative+t*stable+v*white+j*response+z*teacher+.038*assess


def install(mode,w):
    C.prepare=prepare
    C.objective=loss
    P.network=lambda k:Chart(k,mode,w)


def smoke():
    torch.manual_seed(8835)
    torch.set_num_threads(1)
    data=[torch.randn(58,4,235)*.027 for _ in range(3)]
    data[2][:,:,:75]+=.5
    for mode in MODES[:2]:
        install(mode,metric(data))
        feed=[P.feed(d[:6])for d in data]
        x,y=[torch.cat(q)for q in zip(*feed)]
        for k in ARMS:
            m=P.network(k)
            p,v=m(x)
            err=loss(p,y,v,m)
            err.backward()
            assert all(torch.isfinite(t.grad).all()for t in m.parameters())
            torch.testing.assert_close(p[:1],m(x[:1])[0],atol=1.e-5,rtol=1.e-5)
            torch.testing.assert_close(p,m(x.flip(0))[0].flip(0))
            print(mode,k,round(float(err),3),sum(e.numel()for e in m.parameters()))
    history=(torch.randn(2376,75)*.1,torch.randn(2376,16)*.03)
    P.train(data,history,feed,"Secant",5848,16,3,"cpu",False,(16,))
    print("ok")


def util(slot):
    x=subprocess.run(["nvidia-smi","--id="+str(slot%4),
          "--query-gpu=index,utilization.gpu,memory.used,power.draw",
          "--format=csv,noheader,nounits"],capture_output=True,timeout=6,text=True)
    return x.stdout.strip()


def main(home,slot):
    import fcntl
    assert slot in range(8)and os.environ["CUDA_VISIBLE_DEVICES"]==str(slot%4)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    src=home/("src"+BASE[:10])
    assert Path(P.__file__).resolve()==src/"continuum25"/"practice.py"
    assert hashlib.sha256((src/"pins.sha256").read_bytes()).hexdigest()==BASE
    code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    dest=home/("secant_"+code[:10])
    dest.mkdir(exist_ok=True)
    mode=MODES[slot]
    ids=P.I.arrays()[mode]
    gpu=torch.cuda.get_device_name()
    assert "A800"in gpu
    t=time.monotonic()
    print("start",slot,mode,gpu,code,util(slot),flush=True)
    data=[]
    meta={}
    for fam in P.I.FAMILIES:
        z,h=L.draw(home,"study",fam,mode,"cuda")
        data.append(z)
        meta[fam]=[list(z.shape),h]
        print("loaded",fam,len(z),round(time.monotonic()-t,2),flush=True)
    install(mode,metric(data))
    held=[]
    for fam in P.I.FAMILIES:
        z,h=L.draw(home,"design",fam,mode,"cuda")
        held.append(P.feed(z))
        meta["hold"+fam]=[list(z.shape),h]
    dev=P.devcases(home/("src"+DEV[:10]),ids,"cuda")
    print("ready",slot,mode,torch.cuda.memory_allocated(),util(slot),flush=True)
    with (home/f"fourth{slot}.lock").open("a")as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        print("acquired",slot,mode,util(slot),flush=True)
        for a,arm in enumerate(ARMS[(slot//2)%2::2]):
            seed=613837+91382*(slot//4)
            f=dest/f"{mode}_{seed}_{arm}.json"
            ck=f.with_suffix(".pt")
            if f.exists():
                q=json.loads(f.read_bytes())
                assert q["code"]==code and q["meta"]==meta
                assert hashlib.sha256(ck.read_bytes()).hexdigest()==q["weights"]
                continue
            print("begin",mode,seed,arm,flush=True)
            def check(row,model):
                try:
                    row["util"]=util(slot)
                except (OSError,subprocess.TimeoutExpired):
                    row["util"]="unknown"
            model,r=P.train(data,dev,held,arm,seed,steps=STEPS,batch=BATCH,graph=True,
                            scan=SCAN,lr=.00034,on_check=check)
            tmp=ck.with_suffix(".wip")
            torch.save(model.state_dict(),tmp)
            tmp.replace(ck)
            z=dict(code=code,source=BASE,meta=meta,mode=mode,arm=arm,seed=seed,
                   version=str(torch.__version__),graph=True,device=gpu,
                   parameters=sum(p.numel()for p in model.parameters()),history=r,
                   weights=hashlib.sha256(ck.read_bytes()).hexdigest())
            P.publish(f,z)
            del model
            print("written",slot,a,mode,arm,round(time.monotonic()-t,1),flush=True)
    print("complete",slot,mode,flush=True)


if __name__=="__main__":
    if sys.argv[1]=="test":
        smoke()
    else:
        main(Path(sys.argv[1]).resolve(),int(sys.argv[2]))
