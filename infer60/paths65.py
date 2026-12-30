"""Observation-conditioned acquisition in the uncoded transport probe only.

A query supplies one exterior pilot. An arm receives just its own 48
purchased readings. No simulator parameter or interior label is an argument
of estimate(), acquire() or revise().
"""
from pathlib import Path
import sys
import numpy as np
import torch
from reach53.budget import clock,configure
from reach53.aperture import CORE,COMMON,PRICE
from reach53 import archive as ar
from .registry import table
from .identities65 import VELOCITIES,enumerate_cases,GAPS,center
from .uncoded65 import SCALE,key,features,finish,code,arm,tracer,background,world,STRATA
from .coverage65 import shared,columns

JOB="paths65a"
PLANS=("Restricted","Fixed","Original","Posterior","Split","Permuted","Calibration","FixedSplit")
READERS=("Pilot","Revised")
D=440
C=12
BATCH=256


def basis(z):
    x,y=((z+.5)/SCALE).unbind(-1)
    return torch.stack((torch.ones_like(x),x,y,x*x*.5,x*y,y*y*.5),-1)


def compact_grid(g):
    # Leverage: meet the corners of the admissible square and the midpoints
    # of its sides at the most distant lag and the final time.
    u,v=-18,17
    sites=((u,u),(u,v),(v,u),(v,v),(0,u),(0,v),(u,0),(v,0))
    return np.array([(*q,t)for t in (-4,0,-3,-1,-2)for q in sites]+
             [(x,y,-4)for x,y in ((u,8),(u,-9),(v,8),(v,-9),(8,u),(-9,u),(8,v),(-9,v))])


def static(g):
    layout,v,p,_,_,_,_,size=enumerate_cases(g)
    a=layout[0,:27]
    support=compact_grid(g)
    # Exclude pilot collisions if they occur at a previously used landmark.
    blocked=set(map(tuple,a))
    support=np.asarray([x for x in support if tuple(x)not in blocked])
    if len(support)<PRICE:
        support=finish(a,support,layout[0,27:])[27:]
    assert support.shape==(PRICE,3)
    first=support[:16]
    hit=columns(g,v,p,4)
    full=shared(hit,size,return_sites=True)
    lost=size.copy()
    for t in first:
        if tuple(t)in hit:lost[hit[tuple(t)]]=0.
    # With fixed observations already paid, only new slots contribute.
    ignored=set(map(tuple,first))
    valid={k:z for k,z in hit.items()if k not in ignored and (lost[z]>0.).any()}
    add=shared(valid,lost,return_sites=True,price=PRICE-16)
    fixed=finish(a,full,layout[0,27:])
    hybrid=finish(a,np.vstack((first,add)),layout[0,27:])
    earlier=np.zeros((441,75,3),int)
    for vec in VELOCITIES:
        w=np.array(vec)
        earlier[code(w[None])[0]]=arm(layout,w,g)
    control=layout[0 if g==14 else 2]
    return (a,control,fixed,hybrid,support,earlier,hit,v,p,size)


def catalog(g,hit,v,p,size,skip):
    # One table entry per reachable velocity-center pair. If there are
    # several lags hitting the same pair keep the smallest available lag.
    # Aggregate collisions across velocities BEFORE selecting addresses.
    vv={w:i for i,w in enumerate(VELOCITIES)}
    which=np.array([vv[tuple(w)]for w in v])
    mass=np.bincount(which,minlength=D)
    benefit=size/mass[which]
    seen=set()
    for address in skip:seen.update(hit.get(tuple(address),[]))
    q=[]
    index=[]
    for x,ids in hit.items():
        use=[i for i in ids if i not in seen]
        if not use:continue
        index.extend((which[i],len(q),benefit[i])for i in use)
        q.append(x)
        seen.update(ids)
    assert len(q)>=PRICE and len(seen)==len(set(j for ids in hit.values()for j in ids))
    mat=np.zeros((D,len(q)))
    u,i,pay=zip(*index)
    mat[np.array(u),np.array(i)]=np.array(pay)
    assert np.allclose(mat.sum(),sum(pay))
    return np.asarray(q),mat


class Planner:
    def __init__(self,g,device):
        a,restricted,fixed,hybrid,support,earlier,hit,v,p,size=static(g)
        self.g=g
        self.device=device
        def array(z,dtype=torch.double):return torch.as_tensor(z,device=device,dtype=dtype)
        self.array=array
        self.pilot=array(a)
        self.control=array(restricted)
        self.fixed=array(fixed)
        self.hybrid=array(hybrid)
        self.calib=array(np.vstack((a,support)))
        self.earlier=array(earlier)
        self.velocity=array(VELOCITIES)
        self.center=array(CORE)
        self.catalog=[]
        for skip in ([],support[:16]):
            q,mat=catalog(g,hit,v,p,size,skip)
            self.catalog.append((array(q),array(mat)))
        assert np.linalg.matrix_rank(features(a))==10
        self.quick=array(np.linalg.pinv(features(a)))
        moved=self.pilot[None,:,:2]-self.pilot[None,:,2:]*self.velocity[:,None]
        r=basis(moved).cpu().numpy()
        # Orthogonal projection for each velocity with six fitted nuisance coefficients.
        self.project=array(np.eye(27)[None]-r@np.linalg.pinv(r))

    def estimate(self,pilot):
        assert pilot.ndim==2 and pilot.size(1)==27
        # Best fit transport cost for every velocity. All candidate
        # likelihoods use the same pilot residual scale.
        loss=(pilot[:,None,:]*((pilot@self.project.reshape(-1,27).T).view(-1,D,27))).sum(-1)
        loss=loss.clamp_min(0.)
        variance=(loss.amin(1,True)/21.).clamp_min(1.e-8)
        prob=(-.5*loss/variance).softmax(-1)
        q=pilot@self.quick.T
        h11,h12,h22=q[:,4],q[:,5],q[:,6]
        det=h11*h22-h12*h12
        a,b=-SCALE*q[:,7],-SCALE*q[:,8]
        vx=h22*a-h12*b
        vy=h11*b-h12*a
        z=torch.stack((vx,vy),1)/torch.where(det.abs()>1.e-15,det,torch.full_like(det,1.e-15))[:,None]
        u=z.round().clamp(-10.,10.)
        axis=z.abs().argmax(1)
        backup=torch.nn.functional.one_hot(axis,2)*(z>=0.).double().mul(2.).sub(1.)
        u=torch.where((u==0.).all(1,True),backup,u)
        return u,prob

    def acquire(self,obs):
        u,p=self.estimate(obs)
        index=((u[:,0]+10)*21+(u[:,1]+10)).long()
        def common(w):return w[None].expand(len(p),-1,-1)
        def paths(k):
            q,mat=self.catalog[k]
            w=p@mat
            # Stable address order resolves ties without consulting a label.
            ix=torch.argsort(w,descending=True,stable=True)[:,:48-16*k]
            return torch.cat((common(self.calib[:27+16*k]),q[ix]),1)
        return dict(Restricted=common(self.control),Fixed=common(self.fixed),
           Original=self.earlier[index],Posterior=paths(0),Split=paths(1),
           Calibration=common(self.calib),FixedSplit=common(self.hybrid))

    def spatial(self,vel,beta,center,sign):
        # All supported impulses have radius < 1/2 around integer centers.
        # Project the slope change analytically. The constant terms cancel.
        z=self.center
        x,y=((z+.5)/SCALE).unbind(-1)
        d,e,f=beta[...,3],beta[...,4],beta[...,5]
        vx,vy=(vel/SCALE).unbind(-1)
        change=-(vx*d+vy*e)[...,None]*x-(vx*e+vy*f)[...,None]*y
        def one(p):return (p[...,None,:]==z).all(-1).double()
        y=change+sign[...,None]*(one(center)-one(center-vel))
        return y-y.mean(-1,True)

    def old(self,loc,z,u):
        # The original inverse in uncoded65 with six well-determined
        # regression coefficients per case. The pilot is always clean.
        pts=loc[...,:2]-u[:,None]*loc[...,2:]
        mat=basis(pts)
        op=torch.linalg.solve(mat.mT@mat,mat.mT)
        impulse=torch.zeros_like(z)
        for i in range(3):
            beta=(op@(z-impulse).unsqueeze(-1))
            residual=z-(mat@beta)[...,0]
            if i<2:
                impulse=residual.sign()*(residual.abs()>.5)
                impulse[:,:COMMON]=0.
        row=torch.arange(len(z),device=z.device)
        j=residual[:,COMMON:].abs().argmax(1)+COMMON
        center=pts[row,j]
        sign=impulse[row,j]*((center>=-2)&(center<2)).all(1)
        return self.spatial(u,beta[...,0],center,sign),u,sign

    def revise(self,loc,z,pilot_prob):
        # Carry all 440 estimates from the first stage. Augment the top
        # pilot shortlist with a new shortlist from all paid observations.
        n=len(z)
        r=torch.arange(n,device=z.device)
        x,y=((loc[...,:2]+.5)/SCALE).unbind(-1)
        t=loc[...,2]
        m=torch.stack((torch.ones_like(x),x,y,t,.5*x*x,x*y,.5*y*y,x*t,y*t,.5*t*t),-1)
        op=torch.linalg.solve(m.mT@m,m.mT)
        unit=torch.zeros_like(z)
        for i in range(4):
            coef=op@(z-unit).unsqueeze(2)
            residual=z-(m@coef)[...,0]
            if i<3:
                unit=residual.sign()*(residual.abs()>.5)
                unit[:,:COMMON]=0.
        # The four linear identities hold exactly on a transported quadratic.
        a,b=(self.velocity/SCALE).unbind(1)
        _,d,e,f,h,k,l,g,j,s=coef.unbind(1)
        mismatch=((f+d*a+e*b).square()+(g+h*a+k*b).square()+
                  (j+k*a+l*b).square()+(s+g*a+j*b).square())
        anchor=unit.abs().argmax(-1)
        first=loc[r,anchor]
        implied=first[:,None,:2]-first[:,None,2:]*self.velocity
        inside=((implied>=-2)&(implied<2)).all(-1)
        detect=unit[r,anchor]
        mismatch=mismatch+4.*(~inside)*(detect.abs()[:,None])
        first_set=pilot_prob.topk(C,dim=-1).indices
        second_set=mismatch.topk(C,dim=-1,largest=False).indices
        index=torch.cat([first_set,second_set],-1).sort().values
        repeat=torch.zeros_like(index,dtype=torch.bool)
        repeat[:,1:]=index[:,1:]==index[:,:-1]
        vel=self.velocity[index]
        pts=loc[:,None,:,:2]-loc[:,None,:,2:]*vel[:,:,None]
        # Eliminate the six smooth coefficients exactly for each hypothesis,
        # including the null and both signs at all sixteen possible centers.
        # D_j denotes the column of intercepted readings for center j.
        # Its residualized norm and correlation determine the profile RSS.
        bmat=basis(pts)
        gram=bmat.mT@bmat
        z1=z[:,None,:,None]
        base_solve=torch.linalg.solve(gram,bmat.mT@z1)
        resid=z1-bmat@base_solve
        null_cost=resid.square().sum(-2)[...,0]
        inside=((pts>=-2)&(pts<2)).all(-1)
        slot=(4*(pts[...,0]+2)+pts[...,1]+2).long().clamp(0,15)
        d=torch.zeros((*slot.shape,16),device=z.device,dtype=z.dtype)
        d.scatter_(-1,slot[...,None],inside[...,None].double())
        counts=d.sum(-2)
        allowed=(counts>0)&(~d[:,:,:COMMON].any(-2))
        cross=bmat.mT@d
        op=torch.linalg.solve(gram,cross)
        # The minimizer for a fixed center has the sign of the partial
        # correlation with the residual. Remove any pilot-visible bump.
        corr=(d.mT@resid)[...,0]
        energy=(counts-(op*cross).sum(-2)).clamp_min(0.)
        reduction=(2.*corr.abs()-energy).masked_fill(~allowed,-torch.inf)
        decrease,j=reduction.max(-1)
        sign=corr.gather(-1,j[...,None])[...,0].sign()*(decrease>0.)
        response=self.center[j]
        adjust=op.gather(-1,j[...,None,None].expand(-1,-1,6,1))
        slope=base_solve-sign[...,None,None]*adjust
        cost=(null_cost-decrease.relu()).clamp_min(0.)
        cost=cost.masked_fill(repeat,torch.inf)
        j=cost.argmin(1)
        # A sharp estimate approximates the conditional median in the
        # high-certainty case. At ambiguity predict the geometric median.
        noise=(cost.amin(1,True)/69.).clamp_min(1.e-8)
        probability=(-.5*cost/noise).softmax(-1)
        changes=self.spatial(vel,slope[...,0],response,sign)
        def avg(weights):return (weights[...,None]*changes).sum(1)
        mu=avg(probability)
        for _ in range(6):
            w=probability/(changes-mu[:,None]).norm(dim=-1).clamp_min(1.e-10)
            mu=avg(w/w.sum(1,True))
        return mu,vel[r,j],sign[r,j]


def measure(device,fn,*args):
    t=clock(device)
    result=fn(*args)
    return result,clock(device)-t


def unit_norm(x):
    return x.norm(dim=-1)/4.


def check(addr,g,pilot):
    assert torch.equal(addr[:,:COMMON],pilot[None].expand(len(addr),-1,-1))
    radius=(addr[...,:2]+.5).abs().amax(-1)
    assert torch.all((radius>=g+1.5)&(radius<=17.5))
    assert torch.all((addr[...,2]>=-4)&(addr[...,2]<=0))
    assert torch.equal(addr,addr.round()) and addr.shape[1:]==(75,3)
    x=key(addr).sort(1).values
    assert torch.all(x[:,1:]!=x[:,:-1])


def sample(g,warp,limit=None):
    # Only the simulator and scoring process have access to the hidden pair.
    _,v,p,_,_,_,y,mass=enumerate_cases(g)
    choice=np.tile(np.arange(len(p)),2)
    rng=np.random.default_rng(14325601+g)
    co=tracer(rng,len(choice))
    perm=rng.permutation(len(co))
    noise=rng.standard_normal((len(co),5*36*36),dtype=np.float32)
    if limit is not None:
        ii=rng.choice(len(co),size=limit,replace=False)
        choice,co,noise=choice[ii],co[ii],noise[ii]
        perm=rng.permutation(limit)
    vel,centers=v[choice],p[choice]
    core=np.array(CORE)[None]
    drift=center(background(core,co,warp)-background(core+vel[:,None],co,warp))
    lookup={w:i for i,w in enumerate(VELOCITIES)}
    index=np.array([lookup[tuple(w)]for w in vel])
    return vel,centers,co,noise,perm,drift,y[choice],mass[choice],index


def buy(model,g,obs,perm):
    selected={k:[]for k in PLANS if k!="Permuted"}
    u,prob=model.estimate(obs)
    for packet in obs.split(BATCH):
        bought=model.acquire(packet)
        assert set(selected)==set(bought)
        for k in selected:selected[k].append(bought[k])
    book={k:torch.cat(vals)for k,vals in selected.items()}
    book["Permuted"]=book["Split"][model.array(perm,torch.long)]
    for k,addr in book.items():check(addr,g,model.pilot)
    return book,u,prob


@torch.inference_mode()
def experiment(g,setting,device,smoke=False):
    configure()
    kind,sigma,warp=STRATA[setting]
    model,build=measure(device,Planner,g,device)
    data=sample(g,warp,289 if smoke else None)
    vel,c,co,noise,perm,drift,y,size,group=data
    n=len(vel)
    idx=np.arange(n)[:,None]
    a=np.broadcast_to(model.pilot.cpu().numpy(),(n,COMMON,3))
    z0=world(a,vel,c,co,0.,warp)+sigma*noise[idx,key(a).astype(int)]
    pilot=model.array(z0)
    (book,u,prob),acquire=measure(device,buy,model,g,pilot,perm)
    v=model.array(vel)
    if kind=="exact":assert torch.equal(u,v)
    mass=model.array(size)
    lines=[]
    def score(address):
        batches=[]
        loc=address.cpu().numpy()
        event=(loc[...,:2]-loc[...,2:]*vel[:,None]==c[:,None]).all(-1).any(1)
        purchased=model.array(event,torch.bool)
        baseline=0.
        revised=0.
        for sign in (-1.,1.):
            target=model.array(drift+sign*y)
            raw=world(loc,vel,c,co,sign,warp)+sigma*noise[idx,key(loc).astype(int)]
            assert np.array_equal(raw[:,:COMMON],z0)
            z=model.array(raw)
            projected=[]
            for j in range(0,n,BATCH):
                ix=slice(j,j+BATCH)
                out,seconds=measure(device,model.old,address[ix],z[ix],u[ix])
                baseline+=seconds
                new,seconds=measure(device,model.revise,address[ix],z[ix],prob[ix])
                revised+=seconds
                entries=[]
                for answer,estimate,unit in (out,new):
                    correct=(estimate==v[ix]).all(-1)
                    risk=unit_norm(answer-target[ix])
                    hit=purchased[ix]
                    found=unit.abs()>0
                    if kind=="exact":
                        assert torch.all(correct) and torch.equal(found,hit),(k,j,sign,int((found!=hit).sum()),int((~correct).sum()),len(entries))
                        assert torch.allclose(risk,mass[ix]*(~hit),atol=1.e-8,rtol=0.)
                    entries.append(torch.stack((unit_norm(target[ix]),risk,correct,hit,
                              hit&found,(~hit)&found,correct&hit,hit*(risk),risk*(~hit)),1))
                projected.append(torch.stack(entries,1))
            batches.append(torch.cat(projected).cpu().numpy())
            if smoke:
                from .uncoded65 import decode
                # Check the torch implementation against the previous NumPy
                # decoder on exactly these purchased measurements.
                ref,_=decode(z0,raw,loc,a[:1])
                target_cpu=target.cpu().numpy()
                reference=np.linalg.norm(ref-target_cpu,axis=1)/4.
                assert np.allclose(reference,batches[-1][:,0,1],rtol=1.e-7,atol=1.e-8)
        return np.stack(batches).sum(0),baseline,revised
    group_table=[]
    for k in PLANS:
        w,base_s,new_s=score(book[k])
        totals=w.sum(0)
        assert np.isfinite(w).all() and totals.shape==(2,9)
        per_velocity=np.zeros((D,len(READERS),w.shape[2]))
        np.add.at(per_velocity,group,w)
        group_table.append(per_velocity)
        for r,method in enumerate(READERS):
            ref,err,correct,hit,found,miss,recovered,e1,e2=totals[r]
            lines.append(dict(gap=g,setting=kind,plan=k,reader=method,n=n*2,loss=err/ref,
              velocity=correct/(2*n),intercept=hit/(2*n),detected=found/(2*n),
              false_positive=miss/(2*n),correct_hit=recovered/(2*n),hit_error=e1/ref,
              miss_error=e2/ref,decoder_seconds=(base_s,new_s)[r]))
        print("plan",g,kind,k,round(lines[-2]["loss"],6),round(lines[-1]["loss"],6),
              round(lines[-1]["velocity"],4),round(lines[-1]["intercept"],4),flush=True)
    bank=np.stack(group_table,1)
    assert np.allclose(bank[:,:,:,0],bank[:,:1,:1,0])
    return lines,bank,dict(gap=g,setting=kind,setup=build,all_plans=acquire,
                           device=str(device),rows=n)


def worker(home,slot,device):
    g=GAPS[slot//4]
    s=slot%4
    root=home/JOB/str(slot)
    if (root/"finished.json").is_file():
        doc=ar.get(root/"finished.json")
        assert ar.stamp(root/"velocity.npz")==doc["hash"]
    else:
        rows,bank,elapsed=experiment(g,s,device)
        proof=ar.pack(root/"velocity.npz",totals=bank)
        ar.put(root/"finished.json",dict(rows=rows,elapsed=elapsed,hash=proof))
    print("end",slot,flush=True)


def summarize(g,kind,bank,counts):
    assert bank.shape==(D,len(PLANS),len(READERS),9)
    error=bank[...,1].reshape(D,-1)
    values=counts@error
    ratio=values.reshape(len(counts),len(PLANS),len(READERS))
    fixed=[PLANS.index(k)for k in ("Fixed","Restricted","Calibration","FixedSplit")]
    assert np.all(ratio>0.)
    def pack(name,analysis,new,ref,method):
        q=100.*(1.-new/ref)
        lo,hi=np.quantile(q[1:],[.025,.975])
        return dict(gap=g,setting=kind,plan=name,reader=method,against=analysis,
                    gain=q[0],lo=lo,hi=hi)
    for j,k in enumerate(PLANS):
        yield pack(k,"same_plan_Pilot",ratio[:,j,1],ratio[:,j,0],"Revised")
        for z,b in enumerate(READERS):
            yield pack(k,"min_fixed",ratio[:,j,z],ratio[:,fixed,z].min(1),b)
            if k=="Split":
                for name in ("Permuted","Posterior","Original"):
                    yield pack(k,name,ratio[:,j,z],ratio[:,PLANS.index(name),z],b)


def report(home):
    import io,zipfile
    folder=home/JOB
    rng=np.random.default_rng(14325632)
    counts=np.vstack((np.ones((1,D)),rng.multinomial(D,np.full(D,1./D),size=10000)))
    files={}
    log=[]
    timing=[]
    contrast=[]
    for slot in range(8):
        g=GAPS[slot//4]
        kind=STRATA[slot%4][0]
        root=folder/str(slot)
        doc=ar.get(root/"finished.json")
        bank=ar.load(root/"velocity.npz",doc["hash"])["totals"]
        assert len(doc["rows"])==len(PLANS)*len(READERS)
        assert (doc["elapsed"]["gap"],doc["elapsed"]["setting"])==(g,kind)
        timing.append(doc["elapsed"])
        totals=bank.sum(0)
        for i,row in enumerate(doc["rows"]):
            j,b=divmod(i,2)
            assert (row["gap"],row["setting"],row["plan"],row["reader"])==(g,kind,PLANS[j],READERS[b])
            assert abs(row["loss"]-totals[j,b,1]/totals[j,b,0])<1.e-10
            assert abs(row["loss"]-row["hit_error"]-row["miss_error"])<1.e-10
            assert abs(row["velocity"]-totals[j,b,2]/row["n"])<1.e-10
        log.extend(doc["rows"])
        for q in summarize(g,kind,bank,counts):
            if q["plan"]=="Split" and q["reader"]=="Revised":
                print("gain",g,kind,q["against"],*(round(q[k],5)for k in ("gain","lo","hi")),flush=True)
            contrast.append(q)
    for path,rows in (("paths.csv",log),("contrasts.csv",contrast),("timing.csv",timing)):
        table(folder/path,rows)
        files[path]=ar.stamp(folder/path)
    ar.put(folder/"manifest.json",dict(sha256=files))
    buf=io.BytesIO()
    with zipfile.ZipFile(buf,"w")as z:
        for k in ("manifest.json",*files):
            z.writestr(zipfile.ZipInfo(k),(folder/k).read_bytes(),compress_type=zipfile.ZIP_DEFLATED)
    h=ar.sha(buf.getvalue())
    ar.write(home/("paths65_"+h[:12]+".zip"),buf.getvalue())
    print("archive",h,len(buf.getvalue()),flush=True)


if __name__=="__main__":
    job,i,root=sys.argv[1:]
    device="cuda"if torch.cuda.is_available()else"cpu"
    if job=="report":
        report(Path(root))
    elif job=="smoke":
        for gap in GAPS:
            rows,bank,_=experiment(gap,0,device,True)
            assert bank.shape==(D,len(PLANS),len(READERS),9)
        print("smoke PASS",flush=True)
    else:
        assert job==JOB and 0<=int(i)<8
        worker(Path(root),int(i),device)
