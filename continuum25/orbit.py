"""Learn a response as a sum of oriented contributions from exterior traces.

For each view, missing members of an orbit have zero centered reading
and an explicit validity coordinate. Reorientation never supplies a
new observation. All views share a network. The incoming temporal
modes propagate in both directions with learned weights at fixed depth frequencies.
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
ARMS=("Orbit","Scalar","NoPhase","NoBand","Cartesian","NoDiff","NoOrbit","Even",
      "Free","Constant","Pure","NoGain","Center","Raw","Global","Dense")
STEPS=32768
BATCH=128
SCAN=(1024,4096,8192,12288,16384,24576,32768)
plain=C.prepare
standard=C.objective


def grid(mode):
    raw=P.I.sites()[P.I.arrays()[mode]]
    group=[]
    for k in range(4):
        a=raw.copy()
        for j in range(2):
            if k>>j&1:
                a[:,j]=19-a[:,j]
        group.append(list(map(tuple,a)))
    pos=sorted(set().union(*group))
    order=group[0]+sorted(set(pos)-set(group[0]))
    order.extend([(-1,-1,t)for t in range(84-len(order))])
    assert len(order)==84 and len(set(order))==84
    maps=[]
    out=[]
    for k,g in enumerate(group):
        index={v:i for i,v in enumerate(g)}
        maps.append([index.get(x,75)for x in order])
        v=np.arange(160).reshape(4,4,10)
        if k&1:
            v=v[:,::-1]
        if k&2:
            v=v[:,:,::-1]
        out.append(v.flatten())
    return np.asarray(maps,dtype=np.int64),np.asarray(out,dtype=np.int64)


def prepare(x):
    return x


def centered(x):
    m=x.mean(1,keepdim=True)
    # The polarity of the vertical reflection is unknown. Approximate
    # probability of a scalar with a plate contrast from outer values.
    # Never use the family, the latent grid, or any neighboring sample.
    p=torch.sigmoid(19.*(m-.244))
    mu=.5*p
    d=x-mu
    dt=x[:,:8]-x[:,8:16]
    local=(dt.square().mean(1,keepdim=True)+1.e-7).sqrt()
    level=(d.square().mean(1,keepdim=True)+2.5e-5).sqrt()
    return d,p,local,level


def project(z,index):
    x=nn.functional.pad(z,(0,1))
    return x.index_select(1,index.flatten()).reshape(-1,4,84)


def design(data,mode):
    index=torch.tensor(grid(mode)[0],device=data[0].device)
    total=0
    moment=torch.zeros((84,84),device=index.device,dtype=torch.float64)
    for raw in data:
        for a in raw[:98304].split(12288):
            t,_,_,s=centered(a[:,0,:75])
            x=project(t/s,index).reshape(-1,84).double()
            moment.add_(x.T@x)
            total+=len(x)
    l,v=torch.linalg.eigh(moment/total)
    return ((v*(l.clamp_min(0.)+.003).rsqrt())@v.T).float()


def charts():
    # Four temporal coordinates and four horizontal DCT bands.
    u=np.array([[1,1,1,1],[1,-1,1,-1],[1,0,-1,0],[0,1,0,-1]],float)
    u=u/np.linalg.norm(u,axis=1,keepdims=True)
    c=np.cos(np.pi*(np.arange(4)[:,None]+.5)*np.arange(4)[None]/4)
    c/=np.linalg.norm(c,axis=0)
    # [batch, depth, band, temporal] to [batch, time, x, depth]
    a=np.eye(160).reshape(160,10,4,4)
    b=np.einsum('idbt,tv,bx->ivxd',a,u,c.T).reshape(160,160)
    np.testing.assert_allclose(b.T@b,np.eye(160),atol=1.e-12)
    return b


def spatial_modes():
    # Time-frequency quadrature is signed. A bank of plane waves
    # propagating along depth has a learned mix of two directions.
    # Include stationary and alternating modes in the real bank.
    r=np.arange(10)-4.5
    k=np.arange(6)
    angle=(np.pi/6.)*r[:,None]*k
    c=np.cos(angle).T
    s=np.sin(angle).T
    # DCT-II for the DC/Nyquist temporal frequencies.
    a=np.cos((np.pi/10.)*np.arange(10)[:,None]*(r+5.))
    a/=np.linalg.norm(a,axis=1,keepdims=True)
    return a,c,s


def packets():
    # (two directions, six rates, complex amplitude) -> (depth, complex)
    a,c,s=spatial_modes()
    r=np.zeros((44,10,4))
    r[:10,:,0]=a
    r[10:20,:,1]=a
    for i in range(2):
        for k in range(6):
            j=20+12*i+2*k
            y=(1-2*i)*s[k]/np.sqrt(10.)
            z=c[k]/np.sqrt(10.)
            r[j,:,2]=z
            r[j,:,3]=y
            r[j+1,:,2]=-y
            r[j+1,:,3]=z
    return r.reshape(44,40)


def contrast(y):
    return C.contrast(y).reshape(3,-1,4,y.shape[-1])


def polar(a,g):
    return C.multiply(a,C.phase(g))


class Atlas(nn.Module):
    def __init__(self,scheme,mode,white,d=384):
        super().__init__()
        self.scheme=scheme
        m,v=grid(mode)
        self.register_buffer('map',torch.from_numpy(m))
        self.register_buffer('restore',torch.from_numpy(v))
        self.register_buffer('mask',self.map.ne(75).float())
        self.register_buffer('core',torch.from_numpy(P.I.CORE.copy()))
        self.register_buffer('flip',torch.tensor([0.,0.,1.,1.]).view(1,4,1))
        self.register_buffer('white',white)
        self.register_buffer('analysis',torch.tensor(charts(),dtype=torch.float32))
        self.register_buffer('packet',torch.tensor(packets(),dtype=torch.float32))
        # The map from the outer orbit to the transverse strip is
        # shared across all orientations, including each tilt.
        self.read=nn.Sequential(nn.Linear(256,d),*(C.Unit(d)for _ in range(4)),nn.LayerNorm(d))
        self.out=nn.Sequential(nn.Linear(d,768),nn.SiLU(),nn.Linear(768,384))
        # Utility of an action is learned conditional on features,
        # amplitude and the dispersion among reoriented forecasts.
        self.probe=nn.Sequential(nn.Linear(d+48,224),nn.SiLU(),nn.Linear(224,6))

    def coordinates(self,x):
        d,b,a,s=centered(x)
        # The motion scale is strictly local, independent of companion
        # trajectories. Attenuate extrapolation when the trace is nearly
        # stationary. For strongly shifted units test both options.
        if self.scheme=='Raw':
            d=x-x.mean(1,keepdim=True)
            b=b*0.
            s=(d.square().mean(1,keepdim=True)+.000025).sqrt()
        f=1.-2.*b[:,None]*self.flip
        if self.scheme=='Even':
            f=1.+0.*f
        if self.scheme=='NoOrbit':
            f=1.+0.*f
        if self.scheme=='Scalar':
            f=torch.where(b[:,None]>.5,1.-2.*self.flip,1.+self.flip*0.)
        norm=torch.sqrt(.11*s.square()+a.square()+.000004)
        if self.scheme=='NoGain':
            norm=norm*0.+.025
        if self.scheme=='Center':
            norm=s*.36
        y=project(d/s,self.map)*f
        cold=y@self.white
        h=torch.cat([b,torch.log(20.*s),torch.log(a/s),torch.log(40.*norm)],1)
        z=torch.cat([y,cold,self.mask.expand(len(x),-1,-1),h[:,None].expand(-1,4,-1)],2)
        return z,f,norm*40.

    def decode(self,h):
        # [C0 ... C3] each starts with two real spectra and six
        # complex traveling components for either direction.
        w=h[:,:,:176].reshape(-1,4,44)
        a=w[:,:,20:].reshape(-1,4,2,6,2)
        controls=h[:,:,176:320].reshape(-1,4,2,6,3)
        phase,move,strength=controls.unbind(-1)
        # A bounded time-quadrature phase shift per rate, followed
        # by antisymmetric exchange across neighboring DCT bands.
        if self.scheme=="NoPhase":
            phase=phase*0.
        if self.scheme=="NoBand":
            move=move*0.
        if self.scheme in ("Pure","Constant"):
            strength=strength*0.
        if self.scheme=="Constant":
            phase=phase*0.
            move=move*0.
        amp=2.*torch.sigmoid(strength)
        a=polar(a,.46*phase)*amp[...,None]
        def couple(u,g):
            # frequency and direction fixed through exchange
            c,s=C.phase(.3*g).unbind(-1)
            p,q=u[:,0::2],u[:,1::2]
            v=torch.stack([p*c[...,None]-q*s[...,None],
                           q*c[...,None]+p*s[...,None]],2)
            return v.flatten(1,2)
        a=couple(a,move[:,::2])
        a=couple(a.roll(-1,1),move[:,1::2]).roll(1,1)
        r=torch.cat([w[:,:,:20],a.flatten(2)],2)
        u=(r@self.packet).reshape(-1,4,10,4).transpose(1,2)
        v=u.flatten(1)@self.analysis
        if self.scheme in ("Cartesian","Dense"):
            v=h[:,:,:160].flatten(0,1)+0.*v
        return v

    def forward(self,x):
        z,f,norm=self.coordinates(x)
        if self.scheme=="NoOrbit":
            z=z[:,:1].expand_as(z)
        g=self.read(z)
        r=self.out(g)
        y=self.decode(r).view(len(x),4,160)
        if self.scheme!='NoOrbit':
            y=torch.gather(y,2,self.restore.unsqueeze(0).expand(len(x),-1,-1))
        y=y*f*norm[:,None]
        # The polar branch is orientation-conditioned. Average in
        # the physical coordinates only.
        center=y.mean(1)
        g0=g.detach().mean(1)
        b=y.detach().index_select(2,self.core)
        t=center.detach().index_select(1,self.core)
        spread=(b-t[:,None]).square().mean(1)
        q=self.probe(torch.cat([g0,t,t.abs(),spread],1))
        return center,torch.cat([q,y.flatten(1)],1)


def loss(p,y,q,net,pair=True):
    name=net.scheme
    main=standard(p,y,q[:,:6],net,pair=False)
    # Each group is [long/short scale] x [lower/higher perturbation].
    # Equalize family influence within a contrast, before averaging.
    def energy(v):
        return contrast(v).square().mean((1,3))
    c=net.core
    error=p-y
    ref=y.index_select(1,c)
    cut=error.index_select(1,c)
    c1=energy(cut)/energy(ref).clamp_min(.00008)
    c2=energy(error)/energy(y).clamp_min(.0002)
    scale=(c1+.18*c2)
    # Penalize core relative risk and the width by sign interaction.
    # One global coefficient can over-regularize weak dynamics.
    contrast_risk=scale[:,1:].mean()
    common=scale[:,0].mean()
    W=.118
    if name in ("NoDiff","Dense"):
        W=0.
    elif name=="Free":
        W=.035
    elif name=="Global":
        W=.31
    per=q[:,6:].reshape(-1,4,160)
    v=(per-y[:,None]).square().mean(2)
    aux=(v+.005).sqrt().mean()
    if name=="Pure":
        aux=0.*aux
    return main+W*contrast_risk+.033*common+.13*aux


def install(mode,w):
    C.prepare=prepare
    C.objective=loss
    P.network=lambda k:Atlas(k,mode,w)


def smoke():
    torch.manual_seed(5866)
    torch.set_num_threads(1)
    data=[torch.randn(40,4,235)*.025 for _ in range(3)]
    data[2][:,:,:75]+=.5
    for mode in MODES[:2]:
        z=design(data,mode)
        a,r=grid(mode)
        for row in a:
            assert np.array_equal(np.sort(row[row<75]),np.arange(75))
        assert np.array_equal(np.take_along_axis(r,r,axis=1),np.tile(np.arange(160),(4,1)))
        install(mode,z)
        feed=[P.feed(d[:4])for d in data]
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
    P.train(data,history,feed,"Orbit",5848,16,3,"cpu",False,(16,))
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
    dest=home/("orbit_"+code[:10])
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
    install(mode,design(data,mode))
    held=[]
    for fam in P.I.FAMILIES:
        z,h=L.draw(home,"design",fam,mode,"cuda")
        held.append(P.feed(z))
        meta["hold"+fam]=[list(z.shape),h]
    dev=P.devcases(home/("src"+DEV[:10]),ids,"cuda")
    print("ready",slot,mode,torch.cuda.memory_allocated(),util(slot),flush=True)
    with (home/f"third{slot}.lock").open("a")as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        print("acquired",slot,mode,util(slot),flush=True)
        for a,arm in enumerate(ARMS[(slot//2)%2::2]):
            seed=552051+824316*(slot//4)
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
