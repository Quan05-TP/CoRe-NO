"""H310. In-silico change of propagation law, age and unknown mass.

Pair observed initial field and clock across laws. Compare all inference
choices on identical packets. Independently permute query clock order.
The inverse never gets access to generating constants. No public values.
"""
from pathlib import Path
import numpy as np,torch,sys
from . import local307 as p
from .registry import ar,table
from .report69 import archive
e=p.e
a=e.a
D=p.D
JOBS=e.ctrl.JOBS
STAGE="swap310a"
# The generator is H305 with four substeps. Exclude four substeps from the
# receiver. Keep the generator's mass in one arm, withhold it in the other.
RULES=("exact","step2","step3","step5","step8","step16","mid1","mid2","mid5","mid10")
CHOICES=("Global","AllMedian","Late","Shell","Joint","Nearest","BMA","Profile")


def runbank(h,q,z,k,co,info,raw):
    out=[];ys=[]
    for rule in RULES:
        ids=[];L=[]
        for j in (0,1):
            active=torch.where(info[:,9]==j)[0]
            if not len(active):continue
            for ix in active.split(64):
                v=p.evaluate(k,z,h[ix],q[ix],co[ix],raw[ix],rule,j)
                ids.append(ix);L.append(v[:2])
        idx=torch.cat(ids).argsort()
        u,y=[torch.cat(v,0)[idx]for v in zip(*L)]
        out.append(u);ys.append(y)
    return torch.cat(out,1),torch.cat(ys,1)


def scores(aux):
    # Input [request,hypothesis,fields], measured residuals only.
    v=aux.unbind(-1)
    held,slope,late,hist=v[5],v[6],v[13],v[14]
    H=(.55*v[9]+.25*held+.20*slope)
    D=.35*H+.35*late+.3*slope
    E=(v[9].clamp_min(1.e-16).log()+slope.clamp_min(1.e-16).log()+late.clamp_min(1.e-16).log())/3
    return (v[8],v[18],late,H,D,v[9],D,E.exp())


def choices(aux,y):
    b,s,m,_=aux.shape
    idx=torch.arange(b,device=aux.device)[:,None,None]
    col=torch.arange(s,device=aux.device)[None,:,None]
    clock=aux[...,11].long()-13
    pred=y[idx,col,clock].transpose(1,2).reshape(-1,s,16)
    age=clock.transpose(1,2).reshape(-1,s)+13
    aux=aux.transpose(1,2).reshape(-1,s,len(p.FIELDS))
    ii=torch.arange(b*m,device=y.device)
    for title,weight in zip(CHOICES,scores(aux)):
        score=weight.masked_fill(aux[...,4]<.5,torch.inf)
        j=score.argmin(1)
        z=pred[ii,j]
        if title=="BMA":
            w=(-5.*(score/score.amin(1,True).clamp_min(1.e-14)-1.)).softmax(1)
            z=(w[:,:,None]*pred).sum(1)
        yield title,z.reshape(b,m,16),age[ii,j].reshape(b,m),aux[ii,j,0].reshape(b,m)


def summarize(y,age,rate,pred,est,scale):
    def ratio(a,b):return (a-b).norm(dim=-1).sum()/b.norm(dim=-1).sum()
    c=lambda x:x-x.mean(-1,True)
    return dict(shape=float(ratio(c(pred),c(y))),full=float(ratio(pred,y)),hit=float((age==est).double().mean()),
                rate=float((scale/rate[:,None]-1.).abs().median()))


@torch.no_grad()
def run(root,home,i):
    k,ic,law=JOBS[i]
    torch.backends.cuda.matmul.allow_tf32=False
    mesh={typ:a.load(home,k,typ,e.SOURCE)for typ in a.m.MASS}
    h0,q0,y,age,scale=e.ctrl.simulate(mesh["partial"],ic,law,33323+int(ic=="square"))
    n=len(h0)
    rows=[];clock=[]
    start=a.m.tick()
    for noise in (0.,.0001,.01):
        g=torch.Generator(device="cuda").manual_seed(122060+10*int(ic=="square"))
        rms=h0.square().mean(1,True).sqrt()
        h=h0+noise*rms*torch.randn(h0.shape,device=h0.device,dtype=D,generator=g)
        h[:,:36]=h[:,36:72]
        q=q0+noise*rms[:,None]*torch.randn(q0.shape,device=q0.device,dtype=D,generator=g)
        modes=[]
        laws=[]
        # Fit both by mesh. Source lift is shared across masses.
        beta,r,mode=a.first(h,mesh["consistent"])
        for typ,z in mesh.items():
            mask=torch.arange(388,device=h.device)%4!=2
            info,raw=a.sweep(z,h,beta,r,mask)
            laws.append(info[:,9])
            modes.append(runbank(h,q,z,k,beta,info,raw))
        for missing in (False,True):
            use=[j for j in range(len(modes))if not(missing and a.m.MASS[j]=="partial")]
            v,w=[torch.cat([modes[j][l]for j in use],1)for l in (0,1)]
            hit=(torch.stack([laws[j]for j in use])==a.NAMES.index(law)).double()
            for name,pr,cl,s in choices(v,w):
                d=dict(panel=k,initial=ic,law=law,noise=noise,missing=missing,method=name,
                         family=float(hit.mean()),n=n,**summarize(y,age,scale,pr,cl,s))
                rows.append(d)
                if name in ("Profile","Global"):
                    for t in p.HORIZON:
                        mask=age==t
                        clock.append(dict(panel=k,initial=ic,law=law,noise=noise,missing=missing,method=name,
                                       age=t,n=int(mask.sum()),hits=int(((cl==age)&mask).sum())))
            print(i,noise,missing,round(float(hit.mean()),4),rows[-1]["hit"],rows[-1]["shape"],round(a.m.tick()-start,2),flush=True)
    ar.put(root/f"{i}.json",dict(source=e.SOURCE,rows=rows,clock=clock,seconds=a.m.tick()-start))
    print("end",i,flush=True)


def seal(root,home):
    data=[ar.get(root/f"{i}.json")for i in range(8)]
    table(root/"scores.csv",[v for d in data for v in d["rows"]])
    table(root/"clocks.csv",[v for d in data for v in d["clock"]])
    import pandas as pd
    z=pd.read_csv(root/"scores.csv")
    print(z.groupby(["noise","missing","method"])[["family","hit","shape","full"]].mean().round(6).to_string())
    archive(home,root,["scores.csv","clocks.csv"],"pack310_")


if __name__=="__main__":
    name,path,i=sys.argv[1:]
    assert name==STAGE
    if i=="summary":seal(Path(name),Path(path))
    else:run(Path(name),Path(path),int(i))
