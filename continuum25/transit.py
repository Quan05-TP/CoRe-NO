"""Face-to-face increments with explicit temporal quadrature and scale exchange.

Only the initial strip has an unconstrained prediction. In each band
the next depth is an image of BOTH previous faces. Gates come from
one trace. At training time one-step errors with the true predecessor
are auxiliary labels and never part of an inference call.
"""
from pathlib import Path
import hashlib,os,sys,time,json,subprocess
import numpy as np
import torch
from torch import nn
from continuum25 import practice as P, channels as C, packed as L
BASE="355db465bff147e6b0601f64bb1fb00dd23686fdd4fd1eaf65793325f48fedd5"
DEV="edfcf45fb48f9883498e67d61ae437e0f49596723176ed21ecf83407bedba20c"
MODES=("Twelve","Thermal1Now","Cover","Shift","Pair","All","Greedy","Event")
ARMS=("Transit","Free","Weak","NoSign","NoDelay","NoScale","NoStep","Affine",
      "Broad","Short","Flat","NoAnchor","Spectral","Direct","Static","Mismatch")
STEPS=32768
BATCH=160
SCAN=(1024,4096,8192,12288,16384,24576,32768)
plain=C.prepare
standard=C.objective


def basis():
    # (f0+f1+f2+f3), (f0-f1+f2-f3), (f0-f2), (f1-f3)
    # The last two coordinates are the real and negative-imaginary
    # part of the first Fourier mode, with a common normalization.
    a=np.array([[1,1,1,1],[1,-1,1,-1],[1,0,-1,0],[0,1,0,-1]],float)
    u=a/np.linalg.norm(a,axis=1)[:,None]
    b=C.basis().reshape(160,5,2,4,4)
    z=(b.transpose(0,1,2,4,3)@u.T).transpose(0,1,3,2,4).reshape(160,160)
    np.testing.assert_allclose(z@z.T,np.eye(160),atol=1.e-9)
    return z


def prepare(x):
    z=plain(x)
    b=x.mean(1,keepdim=True)
    v=torch.cat([b*2.,torch.tanh(8.*b-2.),10.*x.std(1,keepdim=True,unbiased=False),
                 z[:,158:160]],1)
    return torch.cat((z,v),1)


def whiten(data):
    t=torch.cat([u[:131072,0,:75]for u in data])
    a=plain(t)[:,:75].double()
    s,v=torch.linalg.eigh(a.T@a/len(a))
    return ((v*(s.clamp_min(0.)+.006).rsqrt())@v.T).float()


def turn(x,ab,ad):
    # The temporal DC and Nyquist modes have real-valued gains.
    # The quadrature pair has one gain and a proper phase rotation.
    a=x[...,:2]*ad[...,:2]
    b=C.multiply(x[...,2:],ab)*ad[...,2:]
    return torch.cat([a,b],-1)


def exchange(x,polar):
    a,b=x.unbind(-2)
    c,s=polar.unbind(-1)
    return torch.stack([a*c-b*s,b*c+a*s],-2)


class Reader(nn.Module):
    def __init__(self,scheme,white,d=512):
        super().__init__()
        self.scheme=scheme
        self.register_buffer("core",torch.from_numpy(P.I.CORE.copy()))
        self.register_buffer("white",white)
        self.register_buffer("analysis",torch.tensor(basis(),dtype=torch.float32))
        self.encode=nn.Sequential(nn.Linear(240,d),*(C.Unit(d)for _ in range(4)),nn.LayerNorm(d))
        self.decode=nn.Sequential(nn.Linear(d,1024),nn.SiLU(),nn.Linear(1024,512))
        self.probe=nn.Sequential(nn.Linear(d+32,224),nn.SiLU(),nn.Linear(224,6))
        self.register_buffer("rev",torch.tensor([4,3,2,1,0]))
        self.register_buffer("wrong",torch.tensor([2,4,0,3,1]))
        self.register_buffer("restore",torch.argsort(self.wrong))
        self.register_buffer("scale",torch.tensor([1,2,3,0]))
        self.register_buffer("back",torch.tensor([3,0,1,2]))

    def maps(self,h):
        # 4 distances, 4 transverse frequencies, 2 walls. Three
        # gains, one delay, four cross-wall and four band controls.
        u=h[:,32:416].reshape(-1,4,4,2,12)
        if self.scheme=="Static":
            u=u.mean(1,keepdim=True).expand_as(u)
        angle=u[...,0]
        if self.scheme=="NoDelay":
            angle=0.*angle
        delay=C.phase(angle*.75)
        amp=.10+1.50*torch.sigmoid(u[...,1:4]+.32)
        def tie(g):
            # Use one wall/band rotation for both coordinates of the
            # first frequency. Without this constraint even a no-delay
            # control could synthesize a phase using channel mixing.
            last=g[...,2:].mean(-1,keepdim=True)
            return torch.cat([g[...,:2],last,last],-1)
        wall=C.phase(tie(u[...,4:8].mean(3))*.65)
        bands=tie(u[...,8:12])
        if self.scheme=="NoScale":
            bands=0.*bands
        pair=C.phase(bands[:,:,::2]*.50)
        shift=C.phase(bands[:,:,1::2]*.50)
        return delay,amp,wall,pair,shift

    def step(self,z,maps):
        # z has shape [batch, steps, band, wall, time]. Rotate
        # neighbors on two staggered partitions of the band axis.
        delay,amp,wall,pair,shift=maps
        p=exchange(turn(z,delay,amp),wall)
        def rotate(p,pol):
            b,d=p.shape[:2]
            t=p.reshape(b,d,2,2,2,4).transpose(3,4)
            return exchange(t,pol).transpose(3,4).reshape(b,d,4,2,4)
        p=rotate(p,pair)
        p=rotate(p.index_select(2,self.scale),shift).index_select(2,self.back)
        return p

    def project(self,h):
        scheme=self.scheme
        maps=self.maps(h)
        start=h[:,:32].reshape(-1,1,4,2,4)
        chain=[start]
        for j in range(4):
            step=self.step(chain[-1],[w[:,j:j+1]for w in maps])
            chain.append(step)
        t=torch.cat(chain,1)
        if scheme=="Affine":
            t=t+.5*h[:,:160].reshape_as(t)
        elif scheme=="Direct":
            t=t*0.+h[:,:160].reshape_as(t)
        elif scheme=="Mismatch":
            t=t.index_select(1,self.wrong)
        elif scheme=="Short":
            t=t.index_select(1,self.rev)
        return t.flatten(1)@self.analysis.T

    def forward(self,x):
        u=x[:,:75]
        a=u@self.white
        if self.scheme=="Flat":
            a=u
        v=self.encode(torch.cat((x,a),1))
        h=self.decode(v)
        y=self.project(h)
        z=y.index_select(1,self.core).detach()
        score=self.probe(torch.cat([v.detach(),z,z.abs()],1))
        return y,torch.cat([score,h],1)


def difference(y,core):
    a=C.contrast(y)
    if core is not None:
        a=a.index_select(2,core)
    return a.reshape(3,-1,4,a.shape[-1])


def loss(p,y,q,net,pair=True):
    mode=net.scheme
    core=net.core
    base=standard(p,y,q[:,:6],net,pair=False)
    # Isolated predecessor pass with detached training targets.
    # The inference path never uses this graph or reads a target.
    v=(y@net.analysis).reshape(-1,5,4,2,4)
    if mode=="Mismatch":
        v=v.index_select(1,net.restore)
    elif mode=="Short":
        v=v.index_select(1,net.rev)
    a=net.step(v[:,:-1],net.maps(q[:,6:]))
    delta=(a-v[:,1:]).flatten(1)
    group=C.contrast(delta).reshape(3,-1,4,128)
    transport=(delta.square().mean(1)+.02).sqrt().mean()
    trace=(group.square().mean(3)+.0004).sqrt()[:,:,1:].mean()
    e=difference(p-y,core)
    # Single-observation predictions, finite differences only in loss.
    # Normalize using the RMS of the physical contrast in a minibatch.
    t=difference(y,core)
    denom=t.square().mean((1,3)).clamp_min(.0001)
    power=e.square().mean((1,3))/denom
    strip=difference(p-y,None)
    broad=difference(y,None)
    scale=strip.square().mean((1,3))/broad.square().mean((1,3)).clamp_min(.0002)
    j=(power[:,1:]+.25*scale[:,1:]).mean()
    fixed=C.contrast(p-y).square().mean(2)
    abs_gap=(fixed[:,1:]+.0001).sqrt().mean()
    align=(transport+.6*trace)*.21
    sign=.13*j+.065*abs_gap
    if mode=="Weak":
        sign=.035*j+.065*abs_gap
    elif mode=="Broad":
        sign=.28*j+.065*abs_gap
    elif mode=="Spectral":
        sign=.13*scale[:,1:].mean()+.065*abs_gap+0.*j
    elif mode=="NoSign":
        sign=0.*sign
        align=.21*transport+0.*trace
    if mode in ("Free","NoStep","Direct"):
        align=0.*align
    if mode=="Free":
        sign=0.*sign
    if mode=="NoAnchor":
        align=.126*trace+0.*transport
    return base+align+sign


def install(W):
    C.prepare=prepare
    C.objective=loss
    P.network=lambda k:Reader(k,W)


def smoke():
    torch.set_num_threads(1)
    torch.manual_seed(31327)
    data=[torch.randn(128,4,235)*.035 for _ in range(3)]
    install(whiten(data))
    history=(prepare(torch.randn(2376,75)*.1),torch.randn(2376,16)*.03)
    held=[P.feed(z[:20])for z in data]
    for name in ARMS:
        net=P.network(name)
        x,y=[torch.cat(items)for items in zip(*held)]
        p,q=net(x)
        val=loss(p,y,q,net)
        val.backward()
        r,_=net(x[:1])
        torch.testing.assert_close(r,p[:1],atol=.00001,rtol=.00001)
        assert all(torch.isfinite(v.grad).all()for v in net.parameters())
        b=torch.randn(20,4,4,2,4)
        g=net.maps(torch.randn(20,512))
        z=net.step(b,g)
        torch.testing.assert_close(z.square().sum((2,3,4)),
            turn(b,g[0],g[1]).square().sum((2,3,4)))
        def phase_change(a):
            temp=a[...,2:]
            d=torch.stack([-temp[...,1],temp[...,0]],-1)
            return torch.cat([a[...,:2],d],-1)
        torch.testing.assert_close(phase_change(z),net.step(phase_change(b),g))
        if name=="NoDelay":
            c=b.clone()
            c[...,3]=0.
            assert net.step(c,g)[...,3].abs().max()==0.
        print(name,round(float(val),4),sum(v.numel()for v in net.parameters()))
    P.train(data,history,held,"Transit",4478,16,4,"cpu",False,(16,))
    P.train(data,history,held,"Direct",4478,16,4,"cpu",False,(16,))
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
    dest=home/("transit_"+code[:10])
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
    install(whiten(data))
    held=[]
    for fam in P.I.FAMILIES:
        z,h=L.draw(home,"design",fam,mode,"cuda")
        held.append(P.feed(z))
        meta["hold"+fam]=[list(z.shape),h]
    dev=P.devcases(home/("src"+DEV[:10]),ids,"cuda")
    print("ready",slot,mode,torch.cuda.memory_allocated(),util(slot),flush=True)
    with (home/f"next{slot}.lock").open("a")as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        print("acquired",slot,mode,util(slot),flush=True)
        for a,arm in enumerate(ARMS):
            seed=911203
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
                            scan=SCAN,lr=.00036,on_check=check)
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
