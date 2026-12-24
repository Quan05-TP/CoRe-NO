"""Large-bank development, with an injection-free strip propagator.

All layouts and objectives are tested on development data only. No access
to the H25 public reserve, withheld simulation blocks, or other histories.
"""
from pathlib import Path
import hashlib,os,sys,time,subprocess,json
import numpy as np
import torch
from torch import nn
from continuum25 import channels as C, practice as P, packed as L

MODES=("Twelve","Thermal1Now","Cover","Shift","Pair","All","Greedy","Event")
ARMS=("Cascade","Readout","CascadeFlat","Smooth","CascadeStill","Direct",
      "CascadeMono","CascadeFree","CascadeSplit","CascadeExact","CascadeLocal","Refine")
BASE="355db465bff147e6b0601f64bb1fb00dd23686fdd4fd1eaf65793325f48fedd5"
DEV="edfcf45fb48f9883498e67d61ae437e0f49596723176ed21ecf83407bedba20c"
STEPS=40960
BATCH=160
SCAN=(1024,4096,8192,16384,24576,32768,40960)
vanilla=C.prepare
original=C.objective


def prepare(x):
    z=vanilla(x)
    # Include the DC measurement as a cue for all arms. It can
    # discriminate between physical settings, even with no ID.
    mean=x.mean(1,keepdim=True)
    return torch.cat((z,mean),1)


def whitener(data):
    # Conditional regressions are trained on standardized *correlated*
    # motion. Here ZCA extracts low-amplitude new information too.
    x=torch.cat([u[:131072,0,:75]for u in data])
    x=x-x.mean(1,keepdim=True)
    h=x/(x.square().mean(1,keepdim=True)+.000025).sqrt()
    b=h.double()
    s,v=torch.linalg.eigh(b.T@b/len(x))
    return ((v*(s.clamp_min(0.)+.004).rsqrt())@v.T).float()


class PathNet(nn.Module):
    def __init__(self,scheme,W,d=512,w=128,blocks=4):
        super().__init__()
        self.scheme=scheme
        self.w=w
        self.register_buffer("white",W)
        self.register_buffer("core",torch.from_numpy(P.I.CORE.copy()))
        self.register_buffer("basis",torch.from_numpy(C.basis().T.copy()).float())
        self.encode=nn.Sequential(nn.Linear(240,d),*(C.Unit(d)for _ in range(blocks)),
                                  nn.LayerNorm(d))
        # Controls for 4 moves, one pair of initial conjugate coordinates,
        # optional factors to represent local reflection. No additive
        # sources in the main transition. Same projection at each depth.
        self.control=nn.Linear(d,12*w)
        self.read=nn.Linear(2*w,32,bias=False)
        if scheme in ("Direct","Refine"):
            self.direct=nn.Sequential(nn.SiLU(),nn.Linear(12*w,160))
            if scheme=="Direct":
                del self.read
        self.probe=nn.Sequential(nn.Linear(d+32,256),nn.SiLU(),nn.Linear(256,6))

    def inputs(self,x):
        u=x[:,:75]
        a=u@self.white
        if self.scheme=="CascadeFlat":
            a=u
        b=x[:,160:]
        r=torch.cat([b*2.,b*4.-1.,torch.tanh(10.*b-2.),x[:,158:160]],1)
        if self.scheme=="CascadeFree":
            r=r*0.
        return torch.cat([x[:,:160],a,r],1)

    def move(self,q):
        if self.scheme=="Direct":
            return self.direct(q)
        u=q[:,:2*self.w].reshape(-1,self.w,2)
        a=q[:,2*self.w:].reshape(-1,4,self.w//2,5)
        theta=a[...,:2].flatten(2)
        decay=a[...,2:4].flatten(2)
        mix=a[...,4]
        scheme=self.scheme
        if scheme=="CascadeExact":
            theta=theta.mean(1,keepdim=True).expand_as(theta)
        if scheme=="CascadeStill":
            theta=0.*theta
        if scheme=="CascadeMono":
            mix=0.*mix
        rot=C.phase(.47*theta)
        pol=C.phase(.37*mix)
        shrink=torch.sigmoid(decay+2.15)[...,None]
        z=[u]
        for j in range(4):
            s=C.multiply(u,rot[:,j])*shrink[:,j]
            if j%2:
                s=s.roll(1,1)
            t=C.mixing(s,pol[:,j])
            if j%2:
                t=t.roll(-1,1)
            u=t
            z.append(u)
        y=self.read(torch.stack(z,1).flatten(2)).flatten(1)@self.basis
        if scheme=="Refine":
            y=y+self.direct(q)
        return y

    def forward(self,x):
        v=self.encode(self.inputs(x))
        y=self.move(self.control(v))
        z=y.index_select(1,self.core).detach()
        r=self.probe(torch.cat([v.detach(),z,z.abs()],1))
        return y,r


def loss(p,y,q,net,pair=True):
    # Avoid predicting a large average change that masks an error
    # in propagation of a small disturbance. Use the exact conditional
    # sign and sharpness contrasts, measured on the SAME starts.
    base=original(p,y,q,net,pair=net.scheme!="CascadeSplit",coefficient=.15)
    h=(p-y).reshape(-1,4,4,10)
    local=(h.square().mean((2,3))+.0004).sqrt().mean()
    t=(h[:,1:]-h[:,:-1])
    delta=(t.square().mean((2,3))+.0004).sqrt().mean()
    if net.scheme=="CascadeLocal":
        return base+0.*(local+delta)
    return base+.24*local+.28*delta


def install(W):
    C.prepare=prepare
    C.objective=loss
    def get(name):
        if name in ("Readout","Smooth"):
            model=(C.Direct if name=="Readout"else C.Transfer)(name,d=512,width=80)
            model.trunk[0]=nn.Linear(240,512)
            model.register_buffer("white",W)
            model.trunk=nn.Sequential(Inputs(W),model.trunk)
            return model
        return PathNet(name,W)
    P.network=get


class Inputs(nn.Module):
    def __init__(self,W):
        super().__init__()
        self.scheme="Readout"
        self.register_buffer("white",W)
    def forward(self,x):
        return PathNet.inputs(self,x)


def smoke():
    torch.set_num_threads(1)
    torch.manual_seed(31327)
    data=[torch.rand(128,4,235)*.035 for _ in range(3)]
    install(whitener(data))
    history=(prepare(torch.randn(2376,75)*.1),torch.randn(2376,16)*.03)
    held=[P.feed(z[:20])for z in data]
    for name in ARMS:
        net=P.network(name)
        x,y=held[0]
        p,q=net(x)
        val=loss(p,y,q,net)
        val.backward()
        r,_=net(x[:1])
        torch.testing.assert_close(r,p[:1],atol=.00001,rtol=.00001)
        assert all(torch.isfinite(v.grad).all()for v in net.parameters())
        print(name,round(float(val),4),sum(v.numel()for v in net.parameters()))
    P.train(data,history,held,"Cascade",4478,16,4,"cpu",False,(16,))
    P.train(data,history,held,"Readout",4478,16,4,"cpu",False,(16,))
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
    dest=home/("evo_"+code[:10])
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
    install(whitener(data))
    held=[]
    for fam in P.I.FAMILIES:
        z,h=L.draw(home,"design",fam,mode,"cuda")
        held.append(P.feed(z))
        meta["hold"+fam]=[list(z.shape),h]
    dev=P.devcases(home/("src"+DEV[:10]),ids,"cuda")
    print("ready",slot,mode,torch.cuda.memory_allocated(),util(slot),flush=True)
    with (home/f"replay{slot}.lock").open("a")as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        print("acquired",slot,mode,util(slot),flush=True)
        for a,arm in enumerate(ARMS):
            seed=844031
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
                            scan=SCAN,lr=.00031,on_check=check)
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
