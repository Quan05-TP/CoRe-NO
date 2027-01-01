"""H224. Directional convection and diffusion reference with arbitrary oblique rates.

This is a simulation for development and diagnostics only.
"""
from pathlib import Path
import sys,torch,numpy as np
from . import oblique223 as m,base194 as old,report150 as report
from .registry import table,save,ar
from .report69 import archive
from .design80 import rms,ctr


def cases(i,b=12):
    n=64
    gen=torch.Generator(device="cuda").manual_seed(224033+i*193)
    rand=lambda *s:torch.rand(*s,device="cuda",dtype=torch.double,generator=gen)
    def data():
        # 128 cells per axis with an independent spatial stencil and 3-stage time update.
        size=128
        dev="cuda"
        w=torch.arange(size,dtype=torch.double,device=dev)*.5-n/2.
        k=1.+(rand(b,7,2)*3.).floor()
        sign=1. if i%2==0 else torch.where(rand(b,7)>.5,1.,-1.)
        phase=(w[:,None]*k[:,:,0,None,None]+w[None]*(k[:,:,1]*sign)[:,:,None,None])*np.pi/32.
        u=((phase+rand(b,7,1,1)*2.*np.pi).sin()*(rand(b,7,1,1)-.5)*.65).sum(1)
        nu=.12+rand(b)*.3
        ax=.17+rand(b)*.72
        ay=.14+rand(b)*.67
        a,b0,c=[z[:,None,None]for z in (nu,ax,ay)]
        lap=lambda z,d:(z.roll(1,d)+z.roll(-1,d)-2.*z)*4.
        grad=lambda z,d:(z.roll(-1,d)-z.roll(1,d))
        def fn(z):return a*(lap(z,1)+lap(z,2))-z*(b0*grad(z,1)+c*grad(z,2))
        t=rand(len(u),6).argsort(1)[:,:2]+13
        save=[u[:,::2,::2]]
        for j in range(18):
            for k in range(20):
                f=fn(u)*.05
                g=fn(u+.5*f)*.05
                h=fn(u-f+2.*g)*.05
                u=u+(f+4.*g+h)/6.
            save.append(u[:,::2,::2])
        arr=torch.stack(save,1)
        row=torch.arange(len(u),device=dev)[:,None,None]
        def read(x,t):
            a,b,c=torch.as_tensor(x,device=dev).T
            return arr[row,t[:,:,None]+c,a+n//2,b+n//2]
        h=read(m.e.d.layout(n)[0],t[:,:1]*0)[:,0]
        q=read(m.e.d.short.l.array(14)[0],t)
        y=read(m.e.d.short.l.TARGET,t)
        return h.float(),q.float(),y[:,:,16:]-y[:,:,:16],t,torch.stack((nu,ax,ay),1)
    return data()


def run(root,home,i):
    old.d.data.b.timecheck()
    h,q,y,t,law=cases(i)
    z,u=m.solve(h,q,64)
    met=old.metrics(z,y,m.VIEW,"Oblique"+str(i))
    ok=u[:,0,0]>0
    for j,row in enumerate(met):
        row.update(n=len(z),active=int(ok.sum()),age=int((t==u[:,:,0]).sum()),
                   coefficient=float((law-u[:,0,9:12]).abs().mean()),slope=float(u[:,0,12].median()))
    print(met[0],min(v["shape"]for v in met),flush=True)
    table(root/f"oblique{i}.csv",met)
    print("end",i,flush=True)


def summary(root,home):
    rows=[r for j in range(8)for r in report.read(root/f"oblique{j}.csv")]
    table(root/"stats.csv",rows)
    for r in rows[::len(m.VIEW)]:print(r["panel"],r["active"],r["age"],r["shape"])
    archive(home,root,["stats.csv"],"pack224_")


if __name__=="__main__":
    root,home,i=sys.argv[1:]
    if i=="summary":summary(Path(root),Path(home))
    else:run(Path(root),Path(home),int(i))
