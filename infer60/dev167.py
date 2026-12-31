"""Replay and perturbation checks before H165 predictions, using H153 only."""
from pathlib import Path
import sys,torch,numpy as np
from . import restore167 as m,test164 as old,report150 as r
from .registry import ar,save,table
from .report69 import archive
from .design80 import ctr,rms
a=old.a
D=a.D
p=a.p
s=a.s
FILE="dev167a"
NAMES=(*m.VAR,"original","Cautious","Phase","Fresh","NoAuth","Cold","ColdRaw","Hard","Weight",
       "Mixture","Skip4th","Direct","Guard","Reversal","Null","Step","Move","Spatial","NoShift")


def tests(h,q,g,arrays):
    n=2
    v,d=arrays
    # Isolate one request with an unchanged solver batch size.
    x,z=m.build(h,q[:,:1],g)
    y0,diag0=m.weigh(v,d)[:2]
    y1,diag1=m.weigh(x,z)[:2]
    point=ctr(y0[:,:1,0]*diag0[:,:1,5,None])
    tiny=ctr(y1[:,:,0]*diag1[:,:,5,None])
    err=float(rms(point-tiny).max()/rms(point).max().clamp_min(1.e-20))
    torch.testing.assert_close(point,tiny,atol=5.e-10,rtol=1.e-6)
    x2,d2=m.build(h[:n],q[:n,:1],g)
    a,b=m.weigh(x2,d2)[:2]
    u=ctr(a[:,:,0]*b[:,:,5,None])
    size=rms(point[:n]-u)/diag0[:n,:1,15].clamp_min(1.e-20)
    return dict(single=err,batch=float(size.max()),
        latent=float((d[:n,:1]-d2).abs().max()),raw=float(rms(x2-v[:n,:1]).max()))


def variants(v,d,cold,dd,ref):
    x,t,w,keep=m.weigh(v,d)
    w0=t[...,5,None]
    def mix(x,w=w0):return ctr(ref+w*(x-ref))
    def without(i):
        mask=torch.as_tensor(i,device=v.device,dtype=torch.bool)
        z,q,_,_=m.weigh(v[:,:,mask],d[:,:,mask])
        return mix(z[:,:,0],q[...,5,None])
    c,dt,_,_=m.weigh(cold,dd)
    idx=w.argmax(2)
    use=m.m.f.select(v[:,:,:,0],idx)
    step=m.m.f.select(v[:,:,:,1],idx)
    roster=[mix(y)for y in x.unbind(2)]+[ref,mix(x[:,:,1],t[...,18,None]),x[:,:,0],x[:,:,2],
             mix(x[:,:,0],t[...,19,None]),mix(c[:,:,0],dt[...,5,None]),c[:,:,0],mix(use),
             mix(x[:,:,1],w0),mix(.5*(x[:,:,0]+x[:,:,1])),
             without([i%10 not in (5,6,8)for i in range(v.size(2))]),
             mix(x[:,:,0],t[...,18,None]),mix(x[:,:,0],(w0>.5).double()),mix(-x[:,:,0]),
             ref*0.,mix(step),mix(x[:,:,0],w0*.5),mix(x[:,:,0]*0.),
             without([i%10 in (4,5,6)for i in range(v.size(2))])]
    out=torch.stack(roster,2)
    assert out.size(2)==len(NAMES)and torch.isfinite(out).all()
    return out,t


@torch.no_grad()
def run(root,home,i):
    start=p.f.b.timecheck()
    doc,old0,names=s.locked(home,a.LOCK)
    k=D.PARTS[i]
    rows=[]
    tests0=[]
    for g in D.GAPS:
        h,q=D.get(home,k,g)
        y=ctr(s.gpu(s.truth(home,k,g)))
        v,d=m.build(h,q,g)
        check=tests(h,q,g,(v,d))
        c,z=m.build(h,q,g,mode="cold")
        for j in (0,):
            ref=old.get(home,k,g,j,old0,doc)[:,:,names.index("Trans_Attention117")]
            out,t=variants(v,d,c,z,ref)
            vals=rms(out-y[:,:,None]).sum((0,1))/rms(y).sum()
            rows.extend(dict(panel=k,slot=j,gap=g,method=name,error=val)for name,val in zip(NAMES,vals.tolist()))
            tests0.append(dict(panel=k,gap=g,**check,**dict(zip(m.BIAS,t.mean((0,1)).tolist()))))
            print(k,g,*[round(float(vals[NAMES.index(x)]),6)for x in ("original","coherent","forecast","power","Cold","Guard")],
                  check["single"],check["batch"],round(p.f.b.clock("cuda")-start,2),flush=True)
    table(root/f"rows{i}.csv",rows)
    table(root/f"check{i}.csv",tests0)
    print("end",i,flush=True)


def report(root,home):
    rows=[v for i in range(8)for v in r.read(root/f"rows{i}.csv")]
    table(root/"check.csv",[v for i in range(8)for v in r.read(root/f"check{i}.csv")])
    table(root/"scores.csv",rows)
    agg=[]
    for g in (14,4):
        for x in NAMES:
            z=[float(t["error"])for t in rows if t["method"]==x and t["gap"]==str(g)]
            assert len(z)==8
            agg.append(dict(gap=g,method=x,error=np.mean(z)))
            if g==14:print(g,x,round(np.mean(z),6))
    table(root/"macro.csv",agg)
    archive(home,root,["check.csv","scores.csv","macro.csv"],"pack167_")


if __name__=="__main__":
    name,path,i=sys.argv[1:]
    if i=="summary":report(Path(name),Path(path))
    else:run(Path(name),Path(path),int(i))
