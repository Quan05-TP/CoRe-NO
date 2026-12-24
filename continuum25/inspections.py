"""Mechanism, reporting and falsification checks after the registered score.

Diagnostic intervals concern paired differences. A positive difference
always favors the proposed choice except for clock comparisons,
where positive favors the timed checkpoint. Power differences have
no privileged sign. Readers retain their identities
in all comparisons.
"""
import csv
import numpy as np
from . import geometry as g, resampling as B, integrate as T, pathwise as P
from . import ambiguity as A, reliability as C
R=g.R


def summary(v):
    a,b=B.interval(v)
    w=v[1:B.START]
    return dict(estimate=v[0],lo=a,hi=b,wins=int((w>0.).sum()),
                ties=int((w==0.).sum()),minimum=w.min())


def delta(a,b):
    return dict(value=a[0],comparison=b[0],**summary(a-b))


def distribution(z,panel,groups,draws):
    # z [seed, window, ...]
    expect=z.shape[2:]
    u=B.distribution(z.reshape(g.NS,len(groups),-1),panel,groups,draws)
    return u.reshape(len(u),*expect)


def probabilities(study,path,tag,draws):
    # Probability comparison is paired over the event labels of the
    # same adjusted prediction. For signed events use the raw answer.
    z=T.array(path,"brier")
    a=T.array(path,"brier_sign")
    assert z.shape==(g.NS,g.LOOK,5,4)and a.shape==(g.NS,3,g.G,3,2)
    macro=[]
    def compare(data,panel,regions,methods,action):
        for j,r in enumerate(regions):
            q=data[:,j]
            for i in range(1,len(methods)+int(len(methods)>2)):
                u=q[:,i]if i<len(methods)else q[:,1:].min(1)
                name=methods[i]if i<len(methods)else "bestOther"
                yield dict(budget=tag,panel=panel,region=r,action=action,model=methods[0],
                    other=name,brier=q[0,0],otherBrier=u[0],**summary(u-q[:,0]))
    for panel,s in R.CUT.items():
        q=distribution(z[:,s],panel,study.units[s],draws)
        if panel in R.MAIN:
            macro.append(R.WT[R.MAIN.index(panel)]*q)
        yield from compare(q,panel,C.REGIONS,C.MODELS,"field")
    yield from compare(sum(macro),"Macro",C.REGIONS,C.MODELS,"field")
    for f,panel in enumerate(g.FAMILY):
        q=distribution(a[:,f],panel,np.arange(g.G),draws)
        yield from compare(q,panel,C.SIGNS,C.PROBES,"signedRaw")


def paths(study,path,tag,draws):
    a=T.array(path,"spectra")
    assert a.shape==(g.NS,len(P.KEEP),3,g.LOOK,7)
    for panel,s in R.CUT.items():
        z=distribution(a[:,:,:,s,:].transpose(0,3,1,2,4),panel,study.units[s],draws)
        x,y,t,v,w,b,e=np.moveaxis(z,-1,0)
        quantities=dict(alignment=g.ratio(x,np.sqrt(y*t)),phase=g.ratio(v,w),
                        skill=g.points(e,b),quadSkill=g.points(t+y-2*x,t),
                        power=g.ratio(y,t))
        for i,band in enumerate(P.BANDS):
            for j,arm in enumerate(P.KEEP[1:],1):
                for metric,q in quantities.items():
                    yield dict(budget=tag,panel=panel,band=band,control=arm,
                               metric=metric,**delta(q[:,0,i],q[:,j,i]))


def transfers(study,path,tag,draws):
    z=T.array(path,"actions")
    hold=T.array(study.root/"aux","signed")
    for k,mode in enumerate(R.LAYOUTS):
        for j,family in enumerate(g.FAMILY):
            q=z[k,:,j]
            scale=np.broadcast_to(hold[k+1,0,j,:,:,0,None],(*q.shape[:3],1))
            v=distribution(np.concatenate((q,scale),axis=-1),family,np.arange(g.G),draws)
            skill=g.points(v[...,:-1],v[...,-1:])
            for h in range(3):
                for a,b in (("full","moving"),("full","background"),("full","frozen"),
                            ("moving","frozen"),("frozenMean","frozen"),
                            ("adjusted","full")):
                    u=skill[:,h]
                    yield dict(budget=tag,layout=mode,family=family,contrast=h+1,first=a,
                        second=b,**delta(u[:,A.IDENTITY.index(a)],u[:,A.IDENTITY.index(b)]))


def layout(study,draws):
    # One fixed development seed, so only test units are resampled.
    replay=T.array(study.root/"aux","replay")
    hold=T.array(study.root/"aux","external")[0,0,:,0]
    assert replay.shape==(len(g.I.MODES)+1,2,g.LOOK)
    for tag in (*R.BUDGETS,"replay"):
        if tag=="replay":
            values=replay.transpose(2,1,0)
            v=np.broadcast_to(values,(g.NS,*values.shape))
            names=["Evolution."+k for k in R.AUX]
            actions=["pilot",*g.I.MODES]
        else:
            names=[R.PRIMARY,R.RAW,"Strong.Symmetric.raw","Response.Direct.raw",
                   "Strong.Intensive.adjusted","Strong.Cross.raw","Trace","FullAKR"]
            actions=list(g.POLICY)
            v=np.stack([study.joint(tag,k,"external")[:,:,[B.EXTERNAL.index(a)for a in names]]
                              for k in range(3)],axis=-1)
        for panel,s in R.CUT.items():
            data=v[:,s]
            base=hold[s]
            w=np.broadcast_to(base[None,:,None,None],(*data.shape[:3],1))
            u=distribution(np.concatenate((data,w),axis=-1),panel,study.units[s],draws)
            risk=g.ratio(u[...,:-1],u[...,-1:])
            for j,reader in enumerate(names):
                t=actions.index("Twelve")
                h=actions.index("Thermal1Now")
                for before in (0,t,h):
                    for after in range(1,len(actions)+1):
                        if after==before:
                            continue
                        a=risk[:,j]
                        choice=actions[after]if after<len(actions)else "bestFixed"
                        b=a[:,after]if after<len(actions)else a[:,1:].min(1)
                        x=100.*(1.-a[:,before])
                        z=100.*(1.-b)
                        # Repeated copies of the same seed in replay are
                        # just a unit-bootstrap computational convenience.
                        d=delta(x,z)
                        if tag=="replay":
                            d.update(wins="",ties="",minimum="")
                        yield dict(budget=tag,panel=panel,reader=reader,policy=actions[before],
                                   other=choice,**d)


def two_clocks(study,draws):
    # Same optimizer path, evaluated twice. A later checkpoint can be
    # either 'fixed' or 'time'. A change in steps is not randomized.
    t,u=[study.joint(part,0,"external")for part in R.BUDGETS]
    for panel,s in R.CUT.items():
        a=np.stack((t[:,s,:B.HOLD+1],u[:,s,:B.HOLD+1]),-1)
        v=distribution(a,panel,study.units[s],draws)
        risk=g.ratio(v,v[:,B.HOLD:B.HOLD+1,:])
        for j,k in enumerate(R.READERS):
            timed,fixed=100.*(1.-risk[:,j,:].T)
            yield dict(panel=panel,reader=k,**delta(timed,fixed))


def by_direction(study,draws):
    # Descriptive amplitude ceiling. For any p,y under squared loss
    # min_{c >= 0} ||cp-y||^2 / ||y||^2 =
    # 1 - max(cos(p,y),0)^2. Apply it to the pooled, raw actuator.
    # This cannot change any prediction or claim a fitted test gain.
    for tag in R.BUDGETS:
        data={}
        with (study.root/tag/"transfer.csv").open()as h:
            for row in csv.DictReader(h):
                fields=("policy","family","contrast","path","strength")
                key=tuple(row[k]for k in fields)
                v=np.array([float(row[k])for k in
                            ("signal","error","power","cross","correct","hit","ties")])
                data.setdefault(key,[]).append(v)
        for key,values in data.items():
            assert len(values)==g.NS
            b,e,p,c,ok,hit,tie=np.mean(values,0)
            optimum=g.ratio(max(c,0.),p)
            ceiling=100.*g.ratio(max(c,0.)**2,b*p)if p>0 else (0. if b>0 else np.nan)
            skill=g.points(e,b)
            if np.isfinite(ceiling):
                assert skill<=ceiling+1.e-8
            yield dict(budget=tag,**dict(zip(fields,key)),skill=skill,
                cos=g.ratio(c,np.sqrt(p*b)),amplitude=np.sqrt(g.ratio(p,b)),
                sign=ok,hit=hit,tie=tie,globalOpt=optimum,ceiling=ceiling,headroom=ceiling-skill)


def run(study,draws=B.DRAWS):
    lists={"brier_pairs":probabilities,"phase_pairs":paths,"path_pairs":transfers}
    for name,action in lists.items():
        rows=[]
        for tag in R.BUDGETS:
            rows.extend(action(study,study.root/tag,tag,draws))
        g.table(study.report/(name+".csv"),rows)
        print("diagnosis",name,len(rows),flush=True)
    for name,action in (("layout",layout),("clocks",two_clocks),("ceiling",by_direction)):
        rows=list(action(study,draws))
        g.table(study.report/(name+".csv"),rows)
        print("diagnosis",name,len(rows),flush=True)
