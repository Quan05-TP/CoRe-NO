"""Challenge each redesigned instrument with its own hidden velocity pairs."""
from . import velocity_pairs as V,sensor_pairs as S
from escape30 import curriculum
from threadpoolctl import threadpool_limits
import numpy as np
import torch,csv


def sample(path,layout,index,side=24,h=16,device="cuda"):
    # A *fresh* warm state. Share the forward directional derivatives
    # across all designs, and refit a different difficult pair for each.
    full,base=S.measurements()
    names=S.designs(layout)
    for i,j in enumerate(S.random_designs(16)[4*index:4*index+4]):
        names["random"+str(i)]=j
    torch.set_num_threads(1)
    with torch.no_grad(),threadpool_limits(1),curriculum.exact():
        sim=V.Twins(3233001+239*index,side=side,h=h,warm=(800,1200,600,1600)[index],device=device)
        sim.grid=tuple(full[:,[2,0,1]].T+np.array([[4],[0],[0]]))
        eps=.012*sim.scale
        direction=np.eye(sim.n)*eps
        f=sim.fields(np.concatenate([direction,-direction]),True)
        i,j,t=full.T
        m=f[:,:,4+t,i,j]
        y=(f[:,:,6]-f[:,:,5])[:,:,8:12,8:12].reshape(len(f),2,16)
        U=(m[:sim.n]-m[sim.n:]).transpose(1,2,0)/(2.*eps)
        W=(y[:sim.n]-y[sim.n:]).transpose(1,2,0)/(2.*eps)
        assert np.isfinite(U).all()
        # Save all sensitivities so a design cost can be recomputed
        # without rerunning finite differences. These are generator
        # diagnostics unavailable to a reconstruction algorithm.
        w={k:np.array(v)for k,v in names.items()}
        np.savez(path/f"sensitivity{index}.npz",x=U,y=W,scale=sim.scale,**w)
        a=np.array([.07,.12,.18])
        r=sim.scale*a
        sol=[]
        orient=[]
        order=[]
        inv=[]
        for name,loc in names.items():
            for k in range(2):
                X=U[k][loc]
                d,h0,info=V.sensitive(W[k],X)
                sol.append(r[:,None]*d)
                orient.append(k)
                inv.append(h0)
                order.append((name,k,loc,info))
        z=np.stack(sol)
        inv=np.stack(inv)
        orient=np.array(orient)
        B=len(order)
        for s in range(5):
            d=z.reshape(-1,sim.n)
            # Evaluate all interventions. Conditional corrections
            # use only the 75 measurements of this particular design.
            y=sim.fields(np.concatenate([d,-d]),True)
            n=B*len(r)
            p=y.reshape(2,n,2,7,20,20)[:,np.arange(n),np.repeat(orient,len(r))]
            p=p.reshape(2,B,len(r),7,20,20)
            slope=(p[0]-p[1])*.5
            whole=slope[:,:,4+t,i,j]
            delta=np.stack([whole[m][:,o[2]]for m,o in enumerate(order)])
            target=(p[:,:,:,6]-p[:,:,:,5])[...,8:12,8:12].reshape(2,B,len(r),16)
            if s==4:
                stats=(p,delta,whole,target)
                break
            corr=delta@inv.transpose(0,2,1)
            c=np.linalg.norm(corr,axis=2)
            shrink=np.minimum(.8,.3*r[None]/np.maximum(c,1.e-16))
            z=z-shrink[:,:,None]*corr
            z=z*(r[None,:,None]/np.linalg.norm(z,axis=2,keepdims=True))
        p,delta,whole,target=stats
        np.savez(path/f"challenge{index}.npz",z=z,peak=np.max(abs(delta),2),
                 half=whole,y=target,amp=a,orientation=orient,
                 names=np.array([o[0]for o in order]),info=np.asarray([o[3]for o in order]))
        print("challenge",index,p.shape,flush=True)


def diagnostics(root,n=4):
    for index in range(n):
        with np.load(root/f"challenge{index}.npz")as q:
            scores=q["half"]
            y=q["y"]
            with np.load(root/f"sensitivity{index}.npz")as f:
                for j,name in enumerate(q["names"]):
                    b=S.rms(y[:,j]).mean(0)
                    floor=.5*S.rms(y[0,j]-y[1,j])
                    for take in np.unique(q["names"]):
                        x=scores[j][:,f[str(take)]]
                        for i,amp in enumerate(q["amp"]):
                            yield dict(case=index,view="HV"[q["orientation"][j]],amp=amp,
                                constructed=str(name),measured=str(take),
                                rank=int(q["info"][j,0]),sensitivity=q["info"][j,3],
                                residual=q["info"][j,4],lower=floor[i],reference=b[i],
                                ratio=floor[i]/max(b[i],1.e-15),peak=np.max(abs(x[i])),
                                l2=np.linalg.norm(x[i]))


def run(root,layout,dest,n=4):
    root.mkdir(exist_ok=True,parents=True)
    for j in range(n):
        if not (root/f"challenge{j}.npz").exists():
            sample(root,layout,j)
    q=list(diagnostics(root,n))
    with dest.open("w",encoding="ascii",newline="")as f:
        w=csv.DictWriter(f,fieldnames=list(q[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(q)
