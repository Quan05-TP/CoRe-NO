"""Analytic check of what a finite velocity/decay fit really identifies.
Use exterior observations of changing Fourier fields only, never H153 records.
"""
from pathlib import Path
import numpy as np,torch,sys,time
from . import law157 as z, dev157 as dev,report150 as r
from .design80 import rms,ctr
from .registry import ar,table
from .report69 import archive

N=48
CASES=("Drift","Mixed","Damp","Fourth","Cubic","Radial","Split","Turn")
G=(14,4)
D=torch.double
PANEL=("Spatial","Fit","Free","NoUpdate","NoLag","Held","Joint","Pure","Scale","Reversed","Flat","Zero")
STAGE="law158a"


def draw(key,g,band):
    gen=torch.Generator(device="cuda").manual_seed(591045+key*9817+band*153)
    rand=lambda *shape:torch.randn(*shape,dtype=D,device="cuda",generator=gen)
    H,t,Q,age,k,r,P=z.build(g,128,band,"cuda")
    a=torch.complex(rand(N,len(k)),rand(N,len(k)))*torch.exp(-.55*(r/.19).square())/np.sqrt(len(k))
    b=rand(N,2)
    v=b/b.norm(dim=-1,keepdim=True)*(1.3+.65*rand(N,1).tanh())
    dot=(v@k.T)
    decay=.34+.16*rand(N,1).tanh()
    phase=[dot,dot,dot*0.,dot*0.,dot*r.square()*7.,v.norm(dim=-1,keepdim=True)*r,
           dot*torch.where(k[:,1]>0.,1.,-1.),dot][key]
    attenuation=[0.,decay*r.square(),decay*r.square(),8.*decay*r**4,0.,0.,0.,0.][key]
    clock=torch.randint(26,94,(N,3),device="cuda",generator=gen)
    def field(coord,when):
        # Independent synthesis at the full 4,060 historical locations.
        pt=coord[:,:2]+.5
        e=coord[:,2][None,None,:,None]+when[:,:,None,None]-2.
        time=e if key!=7 else 21.-(e-21.).abs()
        values=((a[:,None,None]*torch.exp(1j*(pt@k.T-time*phase[:,None,None])-
                 e*torch.as_tensor(attenuation,device=k.device).broadcast_to((N,len(k)))[:,None,None])).sum(-1).real)
        return values
    as_d=lambda t:torch.as_tensor(t,device=k.device,dtype=D)
    hist=as_d(z.l.past(g)[0])
    h=torch.cat([field(pt,clock[:,:1]*0.)for pt in hist.split(128)],2).squeeze(1)
    q=field(as_d(z.l.array(g)[0]),clock)
    target=field(as_d(z.l.TARGET),clock)
    y=ctr(target[...,16:]-target[...,:16])
    bias=rand(N,3)*.2
    def trend(c):
        x,y=c[:,:2].T
        return (bias[:,0,None]+bias[:,1,None]*x[None]/23.+bias[:,2,None]*(y[None]/33.)**2)
    return h,q,y,clock-2.,v,trend(hist),trend(as_d(z.l.array(g)[0]))


def merge(pred,stats,local):
    w=stats[...,15]
    tv=(w[...,None]*stats).sum(2)
    vote=(w[...,None,None]*pred).sum(2)
    final=vote[:,:,0]
    shape=(rms(final)/rms(local)).clamp_max(99.)
    err=tv[...,2]
    val=tv[...,1]
    act=tv[...,4]
    fit=tv[...,0]
    a=1./(1.+(err/.18)**4+(val/.16)**4)
    b=1./(1.+(err/.38)**4+(val/.32)**4+(fit/.26)**4)
    def mix(x,k=0):return local+x[...,None]*(vote[:,:,k]-local)
    options=[local,final,vote[:,:,1],vote[:,:,2],vote[:,:,5],mix(a),mix(b),vote[:,:,4],
             mix(a*act),mix(a,6),mix(a,7),local*0.]
    return torch.stack(options,2),tv,a


@torch.no_grad()
def run(root,home,i):
    start=dev.f.b.timecheck()
    rows=[]
    kind=CASES[i]
    for band in (6,14):
        for g in G:
            h,q,y,clock,v,bias,trend=draw(i,g,band)
            dv=z.advance(h,g)
            x=z.packet(q,g)
            torch.testing.assert_close(dv,z.advance(h+bias,g),atol=2.e-12,rtol=2.e-12)
            torch.testing.assert_close(x,z.packet(q+trend[:,None],g),atol=2.e-12,rtol=2.e-12)
            if band==6:
                geom=z.build(g,128,9,"cuda")
                a=z.train(dv[:2],geom,4)
                bad=dv[:2].clone()
                bad[:,4]=0.
                b=z.train(bad,geom,4)
                for k in ("rate","amp","fit","mean","weight"):torch.testing.assert_close(a[k],b[k])
            start0=dev.f.b.clock("cuda")
            pred,stats=z.run(h,q,g,128,9,3)
            elapsed=dev.f.b.clock("cuda")-start0
            # A high-quality spatial null, with the same instrument.
            bank=dev.f.b.kr.packet(h.float(),q.float(),g)[0][:,20:]
            loc=bank[:,:,dev.f.b.kr.NAMES.index("Smooth")]
            answers,tv,w=merge(pred,stats,loc)
            matched=(stats[...,15].argmax(-1)==i).double().mean()if i<6 else tv.new_tensor(-1.)
            ix=stats[...,15].argmax(-1,True)
            times=stats[...,8].gather(-1,ix).squeeze(-1)
            ratio=float((times==clock).double().mean())
            acc=(rms(answers-y[:,:,None]).sum((0,1))/rms(y).sum()).tolist()
            rows.append(dict(case=kind,gap=g,band=band,n=N,seconds=elapsed,law=float(matched),clock=ratio,
                 move=float(w.mean()),fit=float(tv[...,0].median()),held=float(tv[...,1].median()),
                 packet=float(tv[...,2].median()),**dict(zip(PANEL,acc))))
            print(kind,band,g,*[round(r,5)for r in (float(w.mean()),float(matched),ratio,*acc[:4],acc[5])],flush=True)
    table(root/f"a{i}.csv",rows)
    print("end",i,dev.f.b.clock("cuda")-start,flush=True)


def summary(root,home):
    rows=[v for i in range(8)for v in r.read(root/f"a{i}.csv")]
    assert len(rows)==32
    table(root/"scores.csv",rows)
    for g in G:
        for band in (6,14):
            z=[v for v in rows if v["gap"]==str(g) and v["band"]==str(band)]
            print(g,band,*(round(np.mean([float(v[k])for v in z]),5)for k in ("clock","move","Spatial","Fit","Held","Joint","Reversed")))
    archive(home,root,["scores.csv"],"pack158_")


if __name__=="__main__":
    folder,path,i=sys.argv[1:]
    if i=="summary":summary(Path(folder),Path(path))
    else:run(Path(folder),Path(path),int(i))
