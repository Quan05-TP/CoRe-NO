"""H174. Simulate independently of the solver, including deliberate misspecification."""
from pathlib import Path
import numpy as np,torch,sys
from . import restore167 as m,layout74 as l,fore149 as f,report150 as r
from .design80 import ctr,rms
from .registry import ar,table
from .report69 import archive
N=48
GAP=14
CASES=("Drift","Viscodrift","Axial","Radial","WrongPeriod","Split","Cubic","Reversal")
NOISE=(0.,1.e-4,1.e-3)
BANDS=(4,7)
HEADS=("Smooth","Deployed","Raw","Power","Cold","NoLevel","WrongAge","Invert","Null","GatedPower",
       "GatedCold","GatedNoLevel","GatedWrongAge","GatedInvert","Held","ZeroFallback")
D=torch.double


def draw(i,k):
    device="cuda"
    gen=torch.Generator(device=device).manual_seed(174601+9973*i+k*47)
    rand=lambda *s:torch.randn(*s,device=device,dtype=D,generator=gen)
    unif=lambda *s:torch.rand(*s,device=device,dtype=D,generator=gen)
    cast=lambda a:torch.as_tensor(a,device=device,dtype=D)
    w=cast([(x,y)for x in range(k+1)for y in range(-k,k+1)if x>0 or y>0])
    assert len(w)==2*k*(k+1)
    period=116.+24.*unif(N,1,1) if i==4 else 128.
    omega=(2.*np.pi/period)*w[None]
    power=(.4+unif(N,1))*1.2
    a=torch.complex(rand(N,len(w)),rand(N,len(w)))*(1.+.05*(w*w).sum(-1))**(-power)
    a=a/a.abs().square().sum(-1,True).sqrt()
    theta=unif(N,1)*np.pi*2.
    velocity=torch.cat((theta.cos(),theta.sin()),1)*(.6+6.8*unif(N,1))
    if i in (2,3):velocity*=0.
    freq=(omega*velocity[:,None]).sum(-1)
    r2=omega.square().sum(-1)
    damp=torch.zeros_like(r2)
    coefficient=torch.zeros(N,1,device=device,dtype=D)
    if i==1:
        coefficient=.015+.48*unif(N,1)
        damp=r2*coefficient
    elif i in (2,3):
        coefficient=.12+2.9*unif(N,1)
        damp=(omega.pow(4).sum(-1) if i==2 else r2.square())*coefficient
    elif i==5:
        freq=torch.where(w[:,1]<0.,-freq,freq)
    elif i==6:
        freq=freq*r2*(4.+7.*unif(N,1))
    offset=rand(N,1,1)*.65
    clock=torch.randint(28,101,(N,2),generator=gen,device=device)
    def evaluate(coords,ticks):
        c=cast(coords)
        t=c[:,2][None,None,:]+ticks[...,None]
        # At frame 23 the reversal shares exactly the same past as a straight path.
        d=23.-(23.-t).abs() if i==7 else t
        u=(omega@(c[:,:2]+.5).T).transpose(1,2)
        phase=u[:,None]-d[...,None]*freq[:,None,None]
        field=torch.exp(torch.complex(-t[...,None]*damp[:,None,None],phase))
        return (field*a[:,None,None]).sum(-1).real+offset
    h=torch.cat([evaluate(j,clock[:,:1]*0)for j in np.array_split(l.past(GAP)[0],32)],2)[:,0]
    q=evaluate(l.array(GAP)[0],clock)
    t=evaluate(l.TARGET,clock)
    y=ctr(t[...,16:]-t[...,:16])
    scale=rms(ctr(h))
    return h,q,y,velocity,coefficient,clock,rand(*h.shape)*scale[:,None],rand(*q.shape)*scale[:,None,None]


def ratio(a,b):return float(a.sum()/b.sum().clamp_min(1.e-24))


@torch.no_grad()
def run(root,home,i):
    tic=lambda:f.b.clock("cuda")
    start=f.b.timecheck()
    rows=[]
    for k in BANDS:
        h,q,y,u,coef,clock,herr,qerr=draw(i,k)
        for noise in NOISE:
            hx=(h+noise*herr).float()
            qx=(q+noise*qerr).float()
            bank=f.b.kr.packet(hx,qx,GAP)[0][:,20:]
            ref=ctr(bank[:,:,f.b.kr.NAMES.index("Smooth")].double())
            t0=tic()
            vals,bias=m.build(hx,qx,GAP)
            x,d,w,keep=m.weigh(vals,bias)
            t1=tic()
            v,ct=m.build(hx,qx,GAP,mode="cold")
            cold,dt=m.weigh(v,ct)[:2]
            t2=tic()
            use=d[...,5]>.5
            def blend(z,on=use):return torch.where(on[...,None],z,ref)
            main=x[:,:,0]
            level=x[:,:,3]
            power=x[:,:,2]
            wrong=x[:,:,4]
            null=torch.zeros_like(main)
            arr=torch.stack((ref,blend(main),main,power,cold[:,:,0],level,wrong,-main,null,blend(power),
                 blend(cold[:,:,0],dt[...,5]>.5),blend(level),blend(wrong),blend(-main),
                 blend(main,d[...,0]<.005),torch.where(use[...,None],main,null)),2)
            assert arr.shape==(N,2,len(HEADS),16)and arr.isfinite().all()
            den=rms(y)
            loss=rms(arr-y[:,:,None])
            score=(loss.sum((0,1))/den.sum()).tolist()
            speed=torch.linalg.vector_norm(d[...,11:13]-u[:,None],dim=-1)
            decay=(d[...,13]-coef).abs()
            hit=(d[...,14]-clock).abs()<.5
            if noise==0:
                clean=arr
                before=use
            delta=loss[:,:,0]-loss[:,:,1]
            tie=1.e-9*den.mean()
            ck=CASES[i]
            def med(t):return float(t.median())
            row=dict(case=ck,band=k,noise=noise,n=N,count=den.numel(),used=int(use.sum()),
                better=int((delta>tie).sum()),worse=int((delta< -tie).sum()),
                active_weight=ratio(den*use,den),hits=int(hit.sum()),hits_used=int((hit&use).sum()),
                v_error=med(speed)if i<5 else "",d_error=med(decay)if i in (1,2,3)else "",
                velocity_01=int((speed<.01).sum())if i<5 else "",
                median_hold=med(d[...,0]),median_fit=med(d[...,1]),median_dispersion=med(d[...,7]),
                median_conditional=med(d[...,16]),relative_drift=ratio(rms(arr[:,:,1]-clean[:,:,1]),den),
                raw_drift=ratio(rms(arr[:,:,2]-clean[:,:,2]),den),changed=int((use!=before).sum()),
                sec=t1-t0,cold_sec=t2-t1,**dict(zip(HEADS,score)))
            rows.append(row)
            print(ck,k,noise,int(use.sum()),round(score[1],6),round(score[2],6),round(tic()-start,2),flush=True)
    table(root/f"case{i}.csv",rows)
    print("end",i,flush=True)


def summary(root,home):
    rows=[v for i in range(8)for v in r.read(root/f"case{i}.csv")]
    assert len(rows)==len(CASES)*len(BANDS)*len(NOISE)
    assert all(abs(float(v["Null"])-1.)<1.e-9 and int(v["better"])+int(v["worse"])<=int(v["used"]) for v in rows)
    table(root/"scores.csv",rows)
    mean=[]
    for target in ("compatible","mismatch"):
        for noise in NOISE:
            for k in (0,*BANDS):
                choose=[v for v in rows if (v["case"]in CASES[:4])==(target=="compatible")and
                      float(v["noise"])==noise and (not k or int(v["band"])==k)]
                add=lambda t:sum(int(v[t])for v in choose)
                avg=lambda t:np.mean([float(v[t])for v in choose])
                row=dict(group=target,noise=noise,band=k,**{j:add(j)for j in
                    ("n","count","used","better","worse","hits","hits_used","changed")},
                    **{j:avg(j)for j in (*HEADS,"relative_drift","raw_drift","active_weight")})
                mean.append(row)
                if not k:print(target,noise,row["count"],row["used"],row["worse"],
                               *(round(row[j],6)for j in HEADS[:5]),flush=True)
    table(root/"means.csv",mean)
    archive(home,root,["scores.csv","means.csv"],"pack174_")


if __name__=="__main__":
    folder,path,i=sys.argv[1:]
    if i=="summary":summary(Path(folder),Path(path))
    else:run(Path(folder),Path(path),int(i))
