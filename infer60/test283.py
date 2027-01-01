"""H283 prospective simulation from commit 27caebcb60cf55ce6946e5a90c13369292883b6c.

Use a second-order time recurrence at twice the spatial resolution.
The solver sees neither the true frequency nor the choice of law.
"""
from pathlib import Path
import torch,numpy as np,sys
from . import dispersion280 as d,lab278 as b
from .registry import ar,save,table,SLOTS
from .report69 import archive
from .design80 import ctr
D=torch.double
STAGE="test283a"
SEED=28365533
PANELS=("Mix","Fractional","Surface","Lattice","Crystal","Current","Broad","Loss")
METHODS=(*d.NAMES,*["prior_"+k for k in b.p.NAMES],"Zero")
N=32


def sample(i,j):
    dev="cuda"
    g=torch.Generator(device=dev).manual_seed(SEED+47371*i+690787*j)
    def draw(lo,hi):
        return lo+(hi-lo)*torch.rand((N,1,1),device=dev,dtype=D,generator=g)
    def noise(*sz):
        return torch.randn(N,*sz,device=dev,dtype=D,generator=g)
    k=2.*np.pi*torch.fft.fftfreq(128,.5,dtype=D,device=dev)
    x,y=k[:,None],k[None]
    p=x*x+y*y
    angle=draw(.0,2.*np.pi)
    along=angle.sin()*x+angle.cos()*y
    aspect=draw(1.05,1.9)
    width=draw(11.,16.).floor()if j==6 else draw(4.,10.).floor()
    band=width*(2.*np.pi/64)
    mask=(p>0)&(p<=band.square()+1.e-13)
    taper=(-.8*(p+(aspect.square()-1.)*along.square())/band.square()).exp()
    A,B=[torch.fft.fft2(noise(128,128))*taper*mask for _ in range(2)]
    s=draw(.45,1.60)
    mu=draw(.05,.50)
    coeff=draw(.35,1.70)
    beta=draw(.5,2.5)
    w2=mu.square()+s.square()*p+coeff.square()*p.square()
    if j==1:w2=mu.square()*.25+s.square()*p.pow(draw(1.10,1.9))
    if j==2:w2=(s*p.sqrt()+coeff*p.pow(1.5))*(p.sqrt()*draw(1.,10.)).tanh()
    if j==3:w2=mu.square()+s.square()*4.*((.5*x).sin().square()+(.5*y).sin().square())
    if j==4:w2=s.square()*(p+(beta.square()-1.)*along.square())
    om=w2.clamp_min(0.).sqrt()
    loss=draw(.02,.22)*p if j==7 else p*0.
    shift=draw(.10,.72)*along if j==5 else p*0.
    alpha=torch.exp(-loss-1j*shift)
    a=A
    z=alpha*(om.cos()*A+om.sin()*B)
    inverse=lambda v:torch.fft.ifft2(v).real[:,::2,::2]
    history=[inverse(a),inverse(z)]
    for t in range(2,19):
        a,z=z,2.*om.cos()*alpha*z-alpha.square()*a
        history.append(inverse(z))
    reference=alpha.pow(18)*((om*18.).cos()*A+(om*18.).sin()*B)
    check=(z-reference).norm()/reference.norm()
    assert check<1.e-11
    field=torch.stack(history,1)
    field=field/field.square().mean((1,2,3),True).sqrt()
    clock=torch.rand(N,6,generator=g,device=dev).argsort(1)[:,:2]+13
    h,q,_=b.sim.gather((field+.005*noise(19,64,64)).float(),clock)
    target=ctr(b.sim.gather(field.float(),clock)[2])
    # Compact exact spectral diagnostic. Weight by the generated initial amplitudes.
    cells=(p<=float(band.max())**2+1.e-13)&(p>0)
    om=om.expand(N,-1,-1)[:,cells]
    delta=shift.expand(N,-1,-1)[:,cells]
    energy=(A.abs().square()+B.abs().square())[:,cells]
    return h,q,target,clock,om,delta,energy,p[cells],float(check)


def file(root,i,j):return root/f"{PANELS[j]}_{i}.npz"


def twin():
    # Equal exterior packets plus opposite local discrete waves. An arbitrary
    # common background may coexist in a two-component measurement system.
    assert len(b.twins())==64
    h,q,y,*_=sample(0,0)
    u=d.solve(h[:8],q[:8])[0]
    v=d.solve(h[:8].clone(),q[:8].clone())[0]
    torch.testing.assert_close(u,v,rtol=1.e-10,atol=1.e-12)
    return float((u-v).abs().max())


@torch.no_grad()
def run(root,home,i):
    tick=lambda:b.sim.p.b.clock("cuda")
    b.sim.p.b.timecheck()
    gap=twin()if i==0 else 0.
    for j,k in enumerate(PANELS):
        fn=file(root,i,j)
        tag=fn.with_suffix(".json")
        if tag.exists():
            assert ar.stamp(fn)==ar.get(tag)["sha"]
            continue
        h,q,y,time,om,shift,energy,p,check=sample(i,j)
        start=tick()
        v,t=d.solve(h,q)
        after=tick()
        w,_=b.p.solve(h,q)
        end=tick()
        values=torch.cat((v,w,torch.zeros_like(y[:,:,None])),2)
        assert values.isfinite().all()
        err=(values-y[:,:,None]).norm(dim=3)
        rate=(t[...,4:5].square()+t[...,5:6].square()*p+t[...,6:7].square()*p.square()).sqrt()
        delta=((rate-om[:,None]).square()+shift[:,None].square())
        freq=((delta*energy[:,None]).sum(-1)/((om.square()+shift.square())*energy).sum(1,True)).sqrt()
        sha=save(fn,errors=err.cpu().numpy(),base=y.norm(dim=2).cpu().numpy(),info=t.cpu().numpy(),
                 freq=freq.cpu().numpy(),age=time.cpu().numpy(),h=h.cpu().numpy(),q=q.cpu().numpy(),y=y.cpu().numpy())
        ar.put(tag,dict(sha=sha,slot=i,panel=k,ours=after-start,prior=end-after,repeat=gap,recurrence=check))
        print("done",i,k,round(after-start,3),flush=True)
    print("end",i,flush=True)


def seal(root,home):
    files={}
    timing=[]
    methods=[]
    cmp=[]
    diagnostic=[]
    rng=np.random.default_rng(SEED)
    systems=[]
    for j,k in enumerate(PANELS):
        shards=[]
        for i in SLOTS:
            fn=file(root,i,j)
            tag=ar.get(fn.with_suffix(".json"))
            assert (tag["slot"],tag["panel"])==(i,k)
            files[fn.name]=tag
            x=ar.load(fn,tag["sha"])
            shards.append({q:x[q]for q in ("errors","base","info","freq","age")})
            timing.append({q:z for q,z in tag.items()if q!="sha"})
        data={q:np.concatenate([x[q]for x in shards])for q in shards[0]}
        a=data["info"]
        clock=np.abs(a[...,1]-data["age"])
        freq=data["freq"]
        base=data["base"].sum(1)
        err=data["errors"].sum(1)
        weights=rng.multinomial(len(base),np.full(len(base),1./len(base)),size=10000)
        w=np.concatenate([np.ones((1,len(base))),weights])
        value=(w@err)/(w@base)[:,None]
        systems.append(value)
        correct=(clock==0)
        ratio=err[:,0].sum()/base.sum()
        assert abs(value[0,0]-ratio)<1.e-12
        diagnostic.append(dict(panel=k,count=len(base),clock=correct.mean(),age_mae=clock.mean(),
            freq10=(freq<.10).mean(),frequency=np.median(freq),residual=np.median(a[...,0]),
            gap=np.median(a[...,10]),admit=(a[...,12]>.5).mean(),
            benefit=(data["errors"][...,0]<data["base"]).mean()))
    groups=dict(previous=list(range(len(d.NAMES),len(METHODS)-1)),
         shared=list(range(1,len(d.NAMES))),all=list(range(1,len(METHODS))))
    for k,v in zip((*PANELS,"Equal8"),(*systems,np.mean(systems,0))):
        for j,name in enumerate(METHODS):
            methods.append(dict(panel=k,method=name,ratio=v[0,j],rank=1+int((v[0]<v[0,j]).sum())))
        def emit(label,rival,values):
            gain=values-v[:,0]
            ci=np.quantile(gain[1:],[.025,.975,.025/6,1.-.025/6])
            cmp.append(dict(panel=k,group=label,method=rival,primary=v[0,0],rival=values[0],gain=gain[0],
               positive=(gain[1:]>0.).mean(),low=ci[0],high=ci[1],low6=ci[2],high6=ci[3]))
        for group,ids in groups.items():
            emit(group,METHODS[ids[v[0,ids].argmin()]],v[:,ids].min(1))
            if k=="Equal8":emit(group+"_separate","per_system",np.mean([x[:,ids].min(1)for x in systems],0))
        print(k,*[round(v[0,z],5)for z in (0,1,4)],round(v[0,groups["previous"]].min(),5))
    out=dict(methods=methods,compare=cmp,timing=timing,diagnostic=diagnostic)
    for key,v in out.items():table(root/(key+".csv"),v)
    ar.put(root/"sealed.json",dict(files=files,seed=SEED,methods=METHODS,fields=d.FIELDS,
         scores={key:ar.stamp(root/(key+".csv"))for key in out}))
    print("locked",ar.stamp(root/"sealed.json"))
    archive(home,root,[*(k+".csv"for k in out),"sealed.json"],"pack283_")


if __name__=="__main__":
    name,path,i=sys.argv[1:]
    assert name==STAGE
    if i=="summary":seal(Path(name),Path(path))
    else:run(Path(name),Path(path),int(i))
