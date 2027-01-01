"""Per-frequency low-dimensional modulation of the inferred travel surface, full histories."""
from pathlib import Path
import sys,math,torch,numpy as np
from . import geo434 as g,locus435 as a,iter436 as op
from .mesh303 import tick
from .registry import ar,save,table
from .report69 import archive
ROOT="smooth437a"
NF=160
NT=1800
KINDS=("reference","coherent","spherical","refined")
def spectral(y):
    q=torch.fft.rfft(y,n=NT,norm="ortho")[...,:NF]
    q[...,0]*=2**(-.5)
    return torch.view_as_real(q).flatten(-2)
def relation(d):
    u=torch.arange(128,device=d.device,dtype=torch.double)-63.5
    v,w=torch.meshgrid(u,u,indexing="ij")
    v=v.flatten();w=w.flatten()
    pol=torch.stack((v*0+1.,v,w,.01*(v*v+w*w)),1)
    co=torch.linalg.solve(pol.T@pol,pol.T@d.double().square())
    # Robust fit to the observed time surface after discarding sensor-near edge pixels.
    for _ in range(5):
        e=(d.double()-(pol@co).clamp_min(1.).sqrt()).abs()
        weights=(1.+e.square()).reciprocal()
        proj=pol.T*weights[None]
        co=torch.linalg.solve(proj@pol,proj@d.double().square())
    s=co[3]*.01
    sx=-co[1]/(2*s)
    sy=-co[2]/(2*s)
    dist=((v-sx).square()+(w-sy).square()).clamp_min(1).sqrt()
    travel=s.sqrt()*dist
    x=v/64
    y=w/64
    c=(v-sx)/dist
    h=(w-sy)/dist
    z=dist/90.-1.
    basis=[x*0+1,x,y,z,c,h,x*y,x*x,y*y,c*c,c*h,c**3,h**3,c**4,c**3*h,
           (c+1j*h).pow(6).real,(c+1j*h).pow(6).imag,(c+1j*h).pow(8).real,(c+1j*h).pow(8).imag]
    basis.extend((z*c*c,z*c*h,1/(.08+z+1.),x**3,y**3,x*x*y,y*y*x))
    b=torch.stack(basis,1)
    # Near-dependent angular / Cartesian basis. Use ridge on standardized columns.
    b=b/b.square().mean(0).clamp_min(.025).sqrt()
    return travel.float(),b.float(),torch.stack([sx,sy,s.sqrt()])
def analytic(d,gain):
    omega=torch.arange(NF,device="cuda")*(-2*math.pi/NT)
    return torch.polar(gain[None].expand(NF,-1),omega[:,None]*d[None])
def reference(d,gain,h):
    # FFT of exactly the same cropped and linearly interpolated kernel as H435.
    out=[];pulse=torch.fft.irfft(h,n=2048)
    t=torch.arange(NT,device="cuda")
    for p,u in zip(d.split(2048),gain.split(2048)):
        p=p.clamp(3.,1796.)
        lag=(t[None]-p.floor().long()[:,None])%2048
        field=pulse[lag]*(1-p.frac()[:,None])+pulse[(lag-1)%2048]*p.frac()[:,None]
        out.append(spectral(field*u[:,None]))
    return torch.view_as_complex(torch.cat(out,0).reshape(-1,NF,2)).T.contiguous()
def real(h):return torch.view_as_real(h).transpose(1,2).reshape(NF*2,-1).contiguous()
def calibrate(x,y,phase,b,reg):
    # Profile the temporal transfer and simultaneous slowly varying directivity.
    # Fitting per frequency still preserves the shared, supervised cone geometry.
    out=[]
    for z,w in zip(phase.split(24),y.split(24)):
        banks=z[:,:,None]*b[None]
        a=torch.view_as_real(banks).permute(1,0,2,3).flatten(1)
        q=(x@a).view(len(x),len(z),b.shape[1],2)
        design=torch.view_as_complex(q).transpose(0,1).contiguous()
        gram=design.mH@design
        target=design.mH@w[...,None]
        ridge=gram.diagonal(dim1=1,dim2=2).real.mean(1)[:,None,None]*reg
        c=torch.linalg.solve(gram+torch.eye(b.shape[1],device=x.device)*ridge,target)
        out.append((banks@c).squeeze(-1))
    return torch.cat(out)
@torch.no_grad()
def run(root,home,i):
    t=tick()
    torch.backends.cuda.matmul.allow_tf32=False
    pack=op.load(home)
    x,y=g.load(home)
    val,vy=g.load(home,"val")
    x=x.flatten(1);val=val.flatten(1)
    rows=[];digests=[]
    for j in range(4*i,4*i+4):
        d,amp,h=(v[j]for v in pack)
        travel,b,co=relation(d)
        target=spectral(y[:,j])
        ref=spectral(vy[:,j])
        tra=torch.view_as_complex(target.reshape(len(x),NF,2)).T
        base=reference(d,amp,h)
        assert ((val[:4]@real(base).T)-spectral(a.forward(val[:4],d[None],amp[None],h[None])[:,0])).abs().max()<1.e-3
        terms=dict(reference=base,coherent=calibrate(x,tra,analytic(travel,(600./travel.clamp_min(65.)).sqrt()),b[:,:5],.0008),
                   spherical=calibrate(x,tra,analytic(travel,(600./travel.clamp_min(65.)).sqrt()),b,.0004),
                   refined=calibrate(x,tra,analytic(d,amp),b,.001))
        out={}
        for kind,kernel in terms.items():
            M=real(kernel)
            resid=val@M.T-ref
            score=resid.norm()/ref.norm()
            inner=(x@M.T-target).norm()/target.norm()
            rows.append(dict(idx=j,kind=kind,fit=float(inner),relative=float(score),sx=float(co[0]),sy=float(co[1]),
                             slowness=float(co[2]),seconds=tick()-t))
            out[kind]=M.cpu().numpy()
        digests.append(save(root/f"channel{j}.npz",**out))
        print(j,[round(r["relative"],6)for r in rows[-4:]],round(tick()-t,2),flush=True)
    ar.put(root/f"r{i}.json",dict(rows=rows,files=digests))
    print("end",i,round(tick()-t,2),flush=True)
def summary(root,home):
    rec=[ar.get(root/f"r{i}.json")for i in range(8)]
    rows=[q for r in rec for q in r["rows"]]
    for kind in KINDS:
        print(kind,np.mean([[q["fit"],q["relative"]]for q in rows if q["kind"]==kind],0))
    files=[k for r in rec for k in r["files"]]
    assert len(set(files))==32
    table(root/"validation.csv",rows)
    ar.put(root/"sealed.json",dict(source=ar.stamp(home/a.ROOT/"sealed.json"),files=files,scores=ar.stamp(root/"validation.csv")))
    print("locked",ar.stamp(root/"sealed.json"))
    archive(home,root,["validation.csv","sealed.json"],"pack437_")
if __name__=="__main__":
    root,home,job=Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3]
    assert root.name==ROOT
    if job=="summary":summary(root,home)
    else:run(root,home,int(job))
