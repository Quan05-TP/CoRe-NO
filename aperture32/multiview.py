"""One set of weights shared by several possible measurement actions."""
import numpy as np
import torch
from torch import nn
from continuum25 import channels as C
from . import data as D, tracks as T, nonlinear as N, train as R, budgets as B

ACTIONS=("fixed","Tracks","Spectral","TracksA")


def atlas(plan,actions=ACTIONS,pad=176):
    point=[D.GRID[plan[k]]for k in actions]
    positions=sorted(set(tuple(T.reflect(p,r)) for a in point for p in a for r in range(4)))
    assert len(positions)<=pad
    idx=[]
    for a in point:
        order=[]
        for r in range(4):
            u=T.find(np.stack([T.reflect(g,r) for g in a]))
            z=[u.get(p,75)for p in positions]+[75]*(pad-len(positions))
            assert sorted(j for j in z if j<75)==list(range(75))
            order.append(z)
        idx.append(order)
    m=torch.tensor(idx,dtype=torch.long)
    item=[N.geometry(plan[k])for k in actions]
    dt=torch.stack([a["dt"]for a in item])
    before=torch.stack([a["before"]for a in item])
    return dict(index=m,mask=(m!=75).float(),before=before,
            slope=dt.sign()/dt.abs().clamp_min(1.),
            factor=(dt!=0.).float().mean(1,keepdim=True).rsqrt(),
            undo=item[0]["undo"],flip=item[0]["flip"],core=item[0]["core"])


class Joint(N.Reader):
    def __init__(self,plan,data,style="Shared",width=384):
        nn.Module.__init__(self)
        self.style=style
        for k,v in atlas(plan).items():self.register_buffer(k,v)
        self.register_buffer("white",self.whiten(data))
        pad=self.index.shape[2]
        self.read=nn.Sequential(nn.Linear(5*pad+8,width),*(C.Unit(width)for _ in range(3)),nn.LayerNorm(width))
        self.output=nn.Sequential(nn.Linear(width,2*width),nn.SiLU(),nn.Linear(2*width,160))
        self.bound=nn.Sequential(nn.Linear(width,128),nn.SiLU(),nn.Linear(128,16))

    def encode(self,data):
        x=data[:,:75]
        key=data[:,75].long()
        idx=self.index.index_select(0,key)
        z=x-x[:,:1]
        z=z-z.mean(1,keepdim=True)
        delta=(x-x.gather(1,self.before.index_select(0,key)))*self.slope.index_select(0,key)
        s=N.rms(z)
        t=N.rms(delta)*self.factor.index_select(0,key)
        ratio=t/s
        warm=torch.sigmoid(24.*(x.mean(1,keepdim=True)-.26))
        if self.style=="Units":
            polarity=(x[:,:2]-x[:,2:4]).mean(1,keepdim=True).abs()/s
            warm=(2.8*(polarity-1.1)).sigmoid()*((.55-ratio)*9.).sigmoid()
        sign=1.-2.*warm[:,None]*self.flip
        h=torch.stack((z/s,delta/t),1)
        h=nn.functional.pad(h,(0,1))
        b=h.gather(2,idx.flatten(1)[:,None].expand(-1,2,-1))
        b=b.reshape(len(x),2,4,-1).transpose(1,2).flatten(2)*sign
        q=(x[:,:8]-x[:,8:16])/t
        e=torch.cat((ratio,ratio.clamp_min(1.e-8).log().clamp(-7.,3.),
                  warm,ratio.sqrt(),N.rms(q),q.abs().mean(1,keepdim=True),
                  (z[:,:8]*z[:,8:16]).mean(1,keepdim=True)/s.square(),
                  (delta*z).mean(1,keepdim=True)/(t*s)),1)
        return b,e.clamp(-10.,10.),sign,t,self.mask.index_select(0,key)

    @torch.no_grad()
    def whiten(self,data):
        m=self.index.shape[-1]*2
        if data is None:return torch.zeros(m,m)
        self.to(data[0].device)
        h=torch.zeros(m,m,device=self.index.device,dtype=torch.double)
        count=0
        for f in data:
            for v in f[:12288].split(2048):
                z=self.encode(v[:,0,:76].double())[0].reshape(-1,m)
                h.add_(z.T@z)
                count+=len(z)
        a,b=torch.linalg.eigh(h/count)
        return ((b*(a.clamp_min(0.)+.005).rsqrt())@b.T).float()

    def hidden(self,x):
        b,e,sign,t,mask=self.encode(x)
        z=b@self.white
        a=torch.cat((b,z,mask,e[:,None].expand(-1,4,-1)),2)
        return self.read(a),sign,t


def sample(bank,plan,seed,only=None):
    source=[]
    device=bank[0].device
    g=torch.Generator(device=device).manual_seed(seed+501)
    loc=torch.as_tensor(np.stack([plan[k]for k in ACTIONS]),device=device,dtype=torch.long)
    for v in bank:
        i=torch.randint(len(ACTIONS),v.shape[:2],generator=g,device=device)
        if only is not None:i.fill_(only)
        p=loc.index_select(0,i.flatten()).view(*i.shape,75)
        x=v.gather(-1,p)
        assert torch.equal(x[:,:,:16],v.index_select(2,loc[0,:16]))
        y=v[:,:,333:]
        source.append(torch.cat((x,i[:,:,None].float(),y),2))
    return source


@torch.no_grad()
def evaluate(model,plan,tests):
    model.eval()
    for split,k,(x,y),g in tests:
        for j,action in enumerate(ACTIONS):
            v=torch.as_tensor(x[:,plan[action]],device="cuda")
            z=torch.cat((v,v.new_full((len(v),1),j)),1)
            preds=[model(a)[0].index_select(1,model.core)/40. for a in z.split(512)]
            q=torch.cat(preds).cpu().numpy()
            assert q.shape==y.shape and np.isfinite(q).all()
            yield action,split,k,R.G.stats(y,q),q


def run(root,dest,styles=("Shared",),seeds=(R.SEED,),cap=12.,steps=4096):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    dest.mkdir(exist_ok=True,parents=True)
    plan=R.plans(root)
    bank=R.source(root)
    tests=R.testset(root)
    for seed in seeds:
        for style in styles:
            name=style+"_"+str(seed)
            target=dest/(name+".csv")
            if target.is_file():continue
            data=sample(bank,plan,seed)
            print("train",style,seed,steps,flush=True)
            model,info,states=B.fit(lambda:Joint(plan,data,style),N.loss,data,seed,
                        limit=cap,fixed=steps,batch=24,quantum=256,maximum=steps*8,lr=.00046)
            (dest/(name+".json")).write_text(R.json.dumps(info,indent=1)+"\n",encoding="utf8")
            rows=[]
            forecast={}
            for checkpoint,weights in states.items():
                model.load_state_dict(weights)
                for a,split,k,m,q in evaluate(model,plan,tests):
                    rows.append(dict(seed=seed,model=style,layout=a,budget=checkpoint,
                            steps=info["used"][checkpoint][0],seconds=info["used"][checkpoint][1],
                            split=split,panel=k,**m))
                    forecast[checkpoint+split+k+a]=q
            torch.save(dict(states=states,meta=info),dest/(name+".pt"))
            np.savez(dest/(name+".npz"),**forecast)
            R.G.save(target,rows)
            del model,weights,states,data
            torch.cuda.empty_cache()
            print("stored",name,len(rows),flush=True)
