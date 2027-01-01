"""H340. Extra simulations. Keep the five new evaluation regimes sealed."""
from .stress339 import a,s0,e,ar,table,archive,JOBS,t,sys,Path,torch,p,save,infer,MODES
from .cross325 import D
STAGE="shift340a"
SEED=613760
N=96
HOLD=("Startup","Coarse","Surface","Reaction","Wide")
TRAIN=("Warm","Window","Leak","Damping","Roundoff")
COND=HOLD+TRAIN
def generate(mesh,config,k,kind,law,ic,seed):
    wave=int(law=="wave")
    g=torch.Generator(device="cuda").manual_seed(seed)
    ref=mesh[0]
    ids=a.columns(ic,16 if ic=="diagonal"else 10,"cuda")
    rand=lambda *sizes:torch.rand(*sizes,generator=g,dtype=D,device="cuda")
    sign=lambda *sizes:2.*rand(*sizes)-1.
    beta=ref["rate"].new_zeros(N,168)
    exp=(.42+.25*sign(N,1))if kind in HOLD else .35
    beta[:,ids]=sign(N,len(ids))/torch.arange(1,len(ids)+1,device="cuda").double().pow(exp)
    age=rand(N,6).argsort(1)[:,:2]+13
    rate=ref["rate"].new_full((N,),.01 if wave else .0001)
    if kind in ("Wide","Window"):rate*=.32*4.1**rand(N)
    init=beta@ref["initial"].T
    if kind=="Coarse":
        Y,_=s0.simulate(config,beta,wave,float(rate[0]),"diag",4.1e-6,rate*0.)
    elif kind=="Warm":
        Y,_=s0.r.integrate(config,beta,wave,float(rate[0]),"warm",8,rate*0.)
    else:
        z=mesh[1]if kind in ("Window","Wide")else ref
        rule="step5"if wave else "step2"
        if kind=="Window":rule="mid5"if wave else "step4"
        if kind=="Wide":rule="mid7"if wave else "step5"
        time=torch.arange(1.,18.,device=rate.device,dtype=D)[None].expand(N,-1)
        lam=z["rate"]
        F=p.evolve(lam,rate,wave,rule,time)
        if kind=="Startup":
            F=F+.004*sign(N,1,1)*(p.evolve(lam,rate,wave,rule,time+1.)-F)
        if kind in ("Damping","Reaction"):
            b=(lam/(lam+550.))[None,None]
            f=(b if kind=="Damping"else (b-.22)*(b-.70)*3.)
            F=F*(time[:,:,None]*f*(sign(N,1,1)*.0007)).exp()
        Y=((beta@z["coeff"].T)[:,None]*F)@z["projection"].T
        if kind in ("Surface","Leak"):
            # A time-dependent smooth discrepancy concentrated near the boundary.
            # Do not assume a source adds no change inside the patch.
            xy=z["xy"]
            d=p.wall(k,xy).clamp_min(0.)
            ell=(.10 if kind=="Surface"else .20)*d.max()
            shell=(-d/ell).exp()
            s=(sign(N,1,1)*.025)*(init.square().mean(1).sqrt())[:,None,None]
            vel=rand(N,1,1)*.6+.1
            X=(xy[:,0]*13.+xy[:,1]*(7. if kind=="Surface"else -10.))
            var=vel*time[:,:,None]+X[None,None,:]
            Y=Y+s*shell[None,None,:]*var.sin()
    seq=torch.cat([init[:,None],init[:,None],Y],1).float().double()
    h=torch.cat([seq[:,0,:36],seq[:,1:11,:388].flatten(1)],1)
    i=torch.arange(len(h),device=h.device)[:,None]
    q=torch.cat([seq[i,age-2,388:397],seq[i,age-1,388:421],seq[i,age,388:421]],2)
    y=seq[i,age,421:]-seq[i,age-1,421:]
    if kind=="Roundoff":
        h[:,424:]+=2.e-6*sign(len(h),h.size(1)-424)
        q+=2.e-6*sign(*q.shape)
    return h,q,y,age,rate

@torch.no_grad()
def run(root,home,i):
    k,ic,law=JOBS[i]
    torch.backends.cuda.matmul.allow_tf32=False
    mesh=[a.load(home,k,m,e.SOURCE)for m in ("consistent","partial","graph")]
    cfg=s0.r.setup(home,k,"cg")
    tic=a.m.tick()
    rows=[];files={}
    for j,kind in enumerate(COND):
        other=(j>=len(HOLD))
        h,q,y,age,rate=generate(mesh,cfg,k,kind,law,ic,SEED+int(ic=="square")+10*j)
        (pr,m,ca,X,Q,sc,w),pred,valid=infer(mesh,cfg,k,h,q)
        arrays=dict(P=pr,m=m,clock=ca,X=X,Q=Q,sc=sc,external=w,law=pred,valid=valid)
        assert all(v.isfinite().all()for v in arrays.values())and y.isfinite().all()
        if other:arrays.update(Y=y,age=age)
        else:files[f"vault_{i}_{j}.npz"]=save(root/f"vault_{i}_{j}.npz",Y=y.cpu().numpy(),age=age.cpu().numpy())
        name=f"{i}_{j}.npz"
        files[name]=save(root/name,**{n:v.cpu().numpy()for n,v in arrays.items()})
        rows.append(dict(i=i,panel=k,basis=ic,law=law,task=kind,n=len(h),part="train"if other else "test",
                         correct=int((pred==a.NAMES.index(law)).sum()),solver=int(valid.sum())))
        print(i,kind,round(a.m.tick()-tic,1),flush=True)
    ar.put(root/f"{i}.json",dict(files=files,source=e.SOURCE,rows=rows,seconds=a.m.tick()-tic))
    print("end",i,flush=True)


def seal(root,home):
    data=[ar.get(root/f"{i}.json")for i in range(8)]
    rows=[r for v in data for r in v["rows"]]
    keep={}
    for i,v in enumerate(data):
        for name,h in v["files"].items():
            assert ar.stamp(root/name)==h
            keep[name]=h
    assert len(keep)==120
    table(root/"counts.csv",rows)
    secs=[v["seconds"]for v in data]
    print("times",*[round(v,2)for v in secs])
    ar.put(root/"sealed.json",dict(files=keep,source=e.SOURCE,seed=SEED,seconds=secs,modes=MODES))
    print("locked",ar.stamp(root/"sealed.json"))
    archive(home,root,["counts.csv","sealed.json"],"pack340_")


if __name__=="__main__":
    name,path,i=sys.argv[1:]
    assert name==STAGE
    if i=="summary":seal(Path(name),Path(path))
    else:run(Path(name),Path(path),int(i))
