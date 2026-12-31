"""Post-lock H163. Separate information, model selection and inference errors."""
from pathlib import Path
import torch,sys,numpy as np
from . import score162 as s,report150 as r
from .design80 import ctr,dot,rms
from .registry import ar,save,table
from .report69 import archive

LOCK="79303ac3b324c5f53b3278f28193e7f5fb75036757324464f808cf5ff31d59c8"
p=s.p
D=p.data
NAMES=("Lens160","Anchor160","Ungated160","Trans_Attention117","Current_NoSign145","Trans_Relay145",
    "Current_Relay145","Kernel_Short","Kernel_Smooth","Legacy_AKR","Frozen_H53","Scale_NowOnly",
    "Legacy_Adaptive","Carbon3_Panel","All_StaticGated","Plain160","Legacy_Trace","Trans_Branch118")


def excess(x,y):
    raw=rms(x-y[:,:,None])
    orig=rms(y)
    den=orig.sum()
    mag=rms(x)
    sy=dot(x,y[:,:,None])
    proj=sy/(mag.square()).clamp_min(1.e-38)
    co=sy/(mag*orig[:,:,None]).clamp_min(1.e-38)
    def avg(d):return d.sum((0,1))/den
    opt=avg(rms(y[:,:,None]-proj[...,None]*x))
    nonneg=avg(rms(y[:,:,None]-proj.clamp_min(0.)[...,None]*x))
    def loss(w):return rms(y[:,:,None]-x*w[...,None])
    lo=torch.zeros_like(raw[0,0])
    hi=lo+3.
    for _ in range(34):
        w=(lo+hi)*.5
        g=((mag.square()*w-sy)/loss(w)).sum((0,1))
        hi=torch.where(g>=0,w,hi)
        lo=torch.where(g>=0,lo,w)
    one=avg(loss(w))
    return torch.stack([avg(raw),avg(mag),avg(co*orig[:,:,None]),opt,nonneg,one,w],-1)


def spectrum(home,k):
    # Only for attribution AFTER scoring, exterior-only models never read this file.
    inv=ar.get(home/D.INPUT/"metadata"/(k+".json"))["source"]
    path=D.data.file(home,k)
    assert ar.stamp(path)==inv["sha"]
    inp=np.load(path,allow_pickle=False,mmap_mode="r")
    x=s.gpu(np.asarray(inp[:,:101,0]).copy()).double()
    assert x.shape==(30,101,128,128)
    w=torch.fft.fft2(x)
    c=torch.fft.fftfreq(128,d=1./128,device=x.device,dtype=x.dtype)
    i,j=torch.meshgrid(c,c,indexing="ij")
    r=torch.sqrt(i*i+j*j)
    sq=torch.maximum(abs(i),abs(j))
    wt=2.*torch.pi/128.
    a=w[:,1:]-w[:,:-1]
    # Empirical diagnostic. Fit a common Fourier multiplier using every
    # pixel from the first 23 frames on 15 runs. Never used for prediction.
    records=[]
    for bn,(F,offset) in enumerate(((w,0),(a,1))):
        u=F[:15,:22]
        v=F[:15,1:23]
        energy=u.abs().square().sum((0,1))
        G=(v*u.conj()).sum((0,1))/energy.clamp_min(energy.max()*1.e-15)
        vel=[-float(torch.angle(G[dx,dy])/wt)for dx,dy in ((1,0),(0,1))]
        # Conditioning of diffusion and simple advection fits with the true
        # first modes. A low rate fit at k=1 may be dominated by rounding.
        for cut,sel in (("history",slice(0,21)),("query",slice(26,99,8))):
            a0=F[15:,sel]
            a1=F[15:,slice(sel.start+1,sel.stop+1,sel.step)]
            norm=a1.abs().square().sum()
            error=lambda z:float(((a1-z).abs().square().sum()/norm).sqrt())
            power=a1.abs().square().sum((0,1))
            shape_power=power*(2.-torch.cos(i*wt)-torch.cos(j*wt))
            def pct(S,f):return float(S[f].sum()/S.sum())
            phase=torch.exp(-1j*wt*(i*vel[0]+j*vel[1]))
            row=dict(panel=k,kind=("field","change")[bn],span=cut,
                     Fourier=error(G*a0),frozen=error(a0),advect=error(phase*a0),speed0=vel[0],speed1=vel[1],
                     mag1=float(G[1,0].abs()),mag2=float(G[2,0].abs()),mag4=float(G[4,0].abs()),
                     mag5=float(G[5,0].abs()),mag55=float(G[5,5].abs()),
                     grad_multiple=float((shape_power.sum()/power.sum()).sqrt()),
                     rms=float((norm/a1.numel()).sqrt()/128.))
            for z in (2,3,4,5,6,7,9,12,18,26):
                row["disc"+str(z)]=pct(shape_power,r<=z)
                row["square"+str(z)]=pct(shape_power,sq<=z)
            records.append(row)
    return records


@torch.no_grad()
def run(root,home,i):
    p.f.b.timecheck()
    doc,old,names=s.locked(home,LOCK)
    k=D.PARTS[i]
    spec=spectrum(home,k)
    table(root/f"spec{i}.csv",spec)
    print(k,[(v["span"],round(v["Fourier"],6),round(v["speed0"],4),round(v["mag4"],6),
         round(v["square5"],6),round(v["disc9"],6))for v in spec if v["kind"]=="change"],flush=True)
    rows=[]
    raw=[]
    for g in D.GAPS:
        y=ctr(s.gpu(s.truth(home,k,g)))
        scale=rms(y).sum()
        path=p.shared(home/p.STAGE,k,g)
        a,tag=s.checked(path,doc["laws"][path.name])
        u=s.gpu(a["pred"]).flatten(2,3)[:,:,:,0]
        stats=s.gpu(a["stats"]).flatten(2,3)
        loss=rms(y[:,:,None]-u)
        kept=s.gpu(a["keep"])
        oracle=float(loss.amin(2).sum()/scale)
        valid=float(loss.masked_fill(~kept,torch.inf).amin(2).sum()/scale)
        vals=[]
        choices=[]
        dim=0
        for j in range(8):
            file=p.f.out(home/p.STAGE,k,g,"time",j)
            new,_=s.checked(file,doc["predictions"][file.name])
            oldv=p.read(home,old,k,g,"time",j)["pred"]
            x=s.gpu(np.concatenate([oldv,new["pred"]],2))
            vals.append(excess(x[:,:,[names.index(k0)for k0 in NAMES]],y))
            e=rms(y[:,:,None]-x)
            choices.append(torch.stack((e.min(2)[0].sum()/scale,e.sum(1).min(1)[0].sum()/scale)))
        diag=torch.stack(vals).mean(0)
        opts=torch.stack(choices).mean(0)
        for name,z in zip(NAMES,diag.cpu().numpy()):
            rows.append(dict(panel=k,gap=g,method=name,error=z[0],magnitude=z[1],alignment=z[2],
                     signed_opt=z[3],positive_opt=z[4],global_opt=z[5],factor=z[6],
                     oracle_all=float(opts[0]),oracle_run=float(opts[1]),oracle_laws=oracle,oracle_kept=valid))
        for j in range(24):
            stat=stats[:,:,j]
            raw.append(dict(panel=k,gap=g,radius=p.m.z.GRIDS[j//6][0],branch=p.m.z.m.SOLVERS[j%6],
                            shape=float(loss[:,:,j].sum()/scale),keep=float(kept[:,:,j].double().mean()),
                            **dict(zip((*p.m.z.m.REPORT,"lag"),stat.median(0).values.median(0).values.tolist()))))
        print(k,g,"oracle",oracle,valid,*opts.tolist(),flush=True)
    table(root/f"attrib{i}.csv",rows)
    table(root/f"paths{i}.csv",raw)
    print("end",i,flush=True)


def summary(root,home):
    files=[]
    for k in ("attrib","spec","paths"):
        rows=[z for i in range(8)for z in r.read(root/f"{k}{i}.csv")]
        files.append(k+".csv")
        table(root/files[-1],rows)
    archive(home,root,files,"pack163_")


if __name__=="__main__":
    job,path,i=sys.argv[1:]
    if i=="summary":summary(Path(job),Path(path))
    else:run(Path(job),Path(path),int(i))
