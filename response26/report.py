"""Paired H26 tests, strict envelopes and descriptive sensitivity analyses.

Runs on either NumPy-only host. Never use an archive as a source of
training or as a mechanism for selecting among observation policies.
"""
import json
import numpy as np
from . import score as S, diagnostics as T
from continuum25 import resampling as B

A,Q,Y,X,P,I,R,H,G=S.A,S.Q,S.Y,S.X,S.P,S.I,S.R,S.H,S.G
N,L,BASE=S.N,S.L,S.BASE
DRAWS=B.DRAWS
SINGLE="one"
ENVELOPE="perPanel"
SQUARE=X.PANEL[2]
ALL=S.U
EXTERNAL=S.V
FAMILIES=I.FAMILIES
MACRO="macro"
FIRST="first"
TOTALS=("fields","signed")
WT=(.25,.25,.5)
LOG=("curves","probability","retention","discrimination",
     "support","physics","paths","decisions","gate","comparisons","envelopes",
     "replicates","public","controlled","thermal","stratified","sensitivity",
     "controls","actions","frequency","gaussian","uncertainty","transport","pace","value")
FILES=tuple(k+".csv" for k in LOG)


def groups(names):
    # The adjusted nominee is reported directly. Exclude it only
    # from the alternative-estimator envelopes.
    assert names in (ALL,EXTERNAL)
    fitted=set(R.READERS)
    adapted=set(P.READERS)
    prev=set(Y.LEGACY)
    allset=set(names)
    simple=set(R.REF)
    new=adapted-fitted
    pools=dict(previous=fitted,reference={k for k in fitted if k.startswith("Reference.")},
        strong={k for k in fitted if k.startswith("Strong.")},
        response={k for k in fitted if k.startswith("Response.")},
        analytic=simple,trace={"Trace","TraceJ0"},matched=adapted,
        outside=fitted|simple,otherNew=new,current=adapted|simple,broad=allset,
        plain={k for k in fitted if k.endswith(".raw")},
        restricted={k for k in fitted if not k.startswith("Response.")})
    if names==EXTERNAL:
        pools["past"]=prev
        pools["practical"]=allset-new
    own={P.NOMINEE+"."+v for v in R.VERSIONS}
    out={kind:np.array([i for i,k in enumerate(names)if k in pool-own])
                           for kind,pool in pools.items()}
    assert all(len(j)>0 for j in out.values())
    assert len(out["previous"])==88 and len(out["matched"])==len(adapted)-2
    return out


def boot(v,panel,draws):
    # All 22 conditions and all 8 times in Square retained on every draw.
    if panel==SQUARE:
        return B.distribution(v.mean(1,keepdims=True),"Collision",np.arange(1),draws)
    return B.distribution(v,panel,np.arange(v.shape[1]),draws)


def thermal_slices():
    pos=np.arange(176)//8
    cond=Y.CONDITIONS
    for j,k in enumerate(cond):
        yield "group",k,pos==j
    for i,tag in enumerate(("rayleigh","prandtl"),1):
        a=np.array([k.split("_")[i] for k in cond])
        for v in sorted(set(a),key=float):
            yield tag,v,a[pos]==v
            yield "without_"+tag,v,a[pos]!=v
    for j in range(8):
        yield "time",str(j),np.arange(176)%8==j


def strata():
    ids=np.arange(Q.NQ)
    ages=np.broadcast_to(ids%2,(Q.NFILE,Q.NQ))
    for i,k in enumerate(FAMILIES):
        for j in range(-1,4):
            tag="all" if j<0 else G.RESOLUTION[i][j]
            use=np.ones(S.NF,bool) if j<0 else S.BINS==j
            yield k,i,tag,"all",use,[0,1]
            if i==2:
                for a in range(2):
                    assert (ages[use]==a).sum()==4*use.sum()
                    yield k,i,tag,str(G.AGES[a]),use,[a]


def compare(meta,trial,rows,replicas,panels,weights,names):
    maps=groups(names)
    scores={}
    for k,v in trial.items():
        assert v.ndim==2 and v.shape[1]==len(names)
        assert v.min()>=0. and np.isfinite(v).all()
        scores[k]=v/v[:,BASE:BASE+1]
    assert np.isclose(sum(weights),1.)
    joint=sum(w*scores[p]for p,w in zip(panels,weights))
    scores[MACRO]=joint
    for panel,a in scores.items():
        ids=dict(**meta,panel=panel)
        left=a[:,S.ID]
        for i,name in enumerate(names):
            rows["comparisons"].append(dict(**ids,rival=name,**B.difference(left,a[:,i])))
            replicas.append(dict(**ids,rival=name,risk=a[0,i],skill=100.*(1.-a[0,i]),
                      **{"r"+str(j):float(v)for j,v in enumerate(a[1:B.START,i])}))
        for cat,idx in maps.items():
            best=np.argmin(a[:,idx],axis=1)
            j=idx[best[0]]
            rival=names[j]
            z=a[:,idx].min(1)
            rows["envelopes"].append(dict(**ids,group=cat,rule=SINGLE,rival=rival,
                         **B.difference(left,z)))
            if panel==MACRO:
                parts=[scores[n][:,idx] for n in panels]
                z=sum(w*v.min(1) for v,w in zip(parts,weights))
                per=" | ".join(names[idx[q[0].argmin()]] for q in parts)
                assert np.all(z<=a[:,idx].min(1)+1.e-12)
                rows["envelopes"].append(dict(**ids,group=cat,rule=ENVELOPE,
                                         rival=per,**B.difference(left,z)))
    return scores


def domain(rows,budget,k,data,draws):
    v=data["field"][k]
    u=data["contrast"][k]
    assert v.shape==(8,Q.PUBLIC,len(EXTERNAL)) and u.shape==(8,3,S.NF,2,3,len(ALL))
    assert S.ID==0
    tags=dict(clock=budget,policy=R.POLICIES[k])
    ext={}
    signals={}
    for name in X.PANEL:
        sl=X.CUT[name]
        a=v[:,sl]
        ext[name]=boot(a,name,draws)
        for j,arm in enumerate(EXTERNAL):
            rows["public"].append(dict(**tags,panel=name,reader=arm,
                  n=a.shape[1],**G.summary(a[:,:,j],a[0,:,BASE])))
        if name==SQUARE:
            methods=groups(EXTERNAL)
            for rule,t,selected in thermal_slices():
                sub=a[:,selected]
                fact=dict(**tags,rule=rule,condition=t,n=int(selected.sum()))
                z=sub.mean((0,1))
                for j,arm in enumerate(EXTERNAL):
                    rows["thermal"].append(dict(**fact,reader=arm,rmse=z[j],
                                          hold=z[BASE],skill=G.points(z[j],z[BASE])))
                for group in ("previous","matched","current","broad"):
                    cols=methods[group]
                    j=cols[z[cols].argmin()]
                    rows["sensitivity"].append(dict(**fact,group=group,strongest=EXTERNAL[j],
                            error=z[0],rival=z[j],gain=100.*(z[j]-z[0])/z[BASE],
                            wins=int((sub[:,:,0].mean(1)<sub[:,:,cols].mean(1).min(1)).sum())))
    for f,name in enumerate(FAMILIES):
        e=u[:,f].sum(2)
        assert e.shape==(N,Q.NFILE,3,len(ALL))
        for j,label in enumerate(T.B.SIGNS):
            risk=boot(e[:,:,j],name,draws)
            if j==0:
                signals[name]=risk
            for h,arm in enumerate(ALL):
                rows["controlled"].append(dict(**tags,panel=name,contrast=label,reader=arm,
                           error=risk[0,h],hold=risk[0,BASE],skill=G.points(risk[0,h],risk[0,BASE])))
            if j>0:
                scores=risk/risk[:,BASE:BASE+1]
                for group,ix in groups(ALL).items():
                    rows["controls"].append(dict(**tags,panel=name,contrast=label,group=group,
                         rival=ALL[ix[scores[0,ix].argmin()]],
                         **B.difference(scores[:,0],scores[:,ix].min(1))))
    for key,f,mesh,age,files,index in strata():
        sub=u[:,f][:,files][:,:,index]
        risk=sub.sum((0,1,2))
        assert risk.shape==(3,len(ALL))
        for j,label in enumerate(T.B.SIGNS):
            for h,arm in enumerate(ALL):
                rows["stratified"].append(dict(**tags,panel=key,mesh=mesh,age=age,
                            contrast=label,reader=arm,error=risk[j,h],hold=risk[j,BASE],
                            skill=G.points(risk[j,h],risk[j,BASE])))
    for test,trial,panels,weights,names in (
        (TOTALS[0],ext,X.PANEL,WT,EXTERNAL),
        (TOTALS[1],signals,FAMILIES,(1./3.,)*3,ALL)):
        compare(dict(**tags,test=test),trial,rows,rows["replicates"],panels,weights,names)
        # Compare removing the clock, holding the same trained weights.
        for i,panel in enumerate(panels):
            if test==TOTALS[0]:
                extra=data["finite"][k][:,X.CUT[panel]]
            else:
                extra=data["diff"][k,:,i,:,0]
            z=boot(extra[...,None],panel,draws)[:,0]
            r=trial[panel]
            rows["actions"].append(dict(**tags,test=test,panel=panel,
                       **B.difference(r[:,0]/r[:,BASE],z/r[:,BASE])))


def reliability(records,budget,data,draws):
    # Rows are probabilities for exactly the same forecast agreement event.
    # AUC, ECE and retention are first computed within a seed.
    table=data["curve"]
    assert table.shape==(L,N,len(T.LABELS),4,2,T.CURVE)
    names=("n","success","probability","brier","ece","auc","ties","distinct")
    for k,policy in enumerate(R.POLICIES):
        for u,(panel,action,region) in enumerate(T.LABELS):
            for j,probe in enumerate(T.B.MODELS):
                raw=table[k,:,u,j]
                stats=np.where(raw[:,1].astype(bool),raw[:,0],np.nan)
                a,b,r=np.split(stats,[8,8+3*T.B.CALIBRATION],axis=1)
                tags=dict(clock=budget,policy=policy,panel=panel,action=action,region=region,probe=probe)
                freq=np.isfinite(a[:,5])
                records["probability"].append(dict(**tags,**dict(zip(names,T.B.average(a))),
                                    defined=int(freq.sum())))
                bins=b.reshape(N,T.B.CALIBRATION,3).sum(0)
                for idx,(count,pref,labels) in enumerate(bins):
                    records["curves"].append(dict(**tags,bin=idx,n=int(count),p=G.ratio(pref,count),
                                                   hit=G.ratio(labels,count)))
                assert bins[:,0].sum()==a[:,0].sum()
                rates=T.B.average(r).reshape(-1,4)
                for v,(hit,e,h,s)in zip(T.B.CHECK,rates):
                    records["retention"].append(dict(**tags,top=v,hit=hit,error=e,hold=h,skill=s))
    for j,group in enumerate(S.ALLSL):
        a=data["traffic"][j]
        n=S.ALLSL[group].stop-S.ALLSL[group].start
        records["frequency"].append(dict(clock=budget,panel=group,rows=n,near=int(a),
                                       far=int(n-a),nearRate=a/n))
        for k,policy in enumerate(R.POLICIES):
            sub=data["support"][k,j]
            np.testing.assert_allclose(sub[0],sub[1]+sub[2],rtol=1.e-10,atol=1.e-14)
            for name,row in zip(T.BITS,sub):
                count=row[0]
                vals=dict(zip(T.SUP[1:],G.ratio(row[1:],count)))
                records["support"].append(dict(clock=budget,panel=group,policy=policy,
                    region=name,n=int(count),share=count/(N*n),**vals))
    # Proper score and paired confidence intervals for the exact decision.
    for k,panel in enumerate([*X.PANEL,*FAMILIES]):
        if k<len(X.PANEL):
            a=data["raw_brier"][:,X.CUT[panel]]
            action,regions="raw",T.B.REGIONS
        else:
            a=data["sign_brier"][:,k-len(X.PANEL)]
            action,regions="signed",T.B.SIGNS
        b=boot(a.reshape(N,a.shape[1],-1),panel,draws).reshape(-1,len(regions),4)
        for j,region in enumerate(regions):
            iz=T.LABELS.index((panel,action,region))
            np.testing.assert_allclose(b[0,j],table[0,:,iz,:,0,3].mean(0),atol=1.e-11)
            for z,model in enumerate(T.B.MODELS[1:],1):
                left,right=b[:,j,0],b[:,j,z]
                gain=right-left
                lo,hi=B.interval(gain)
                records["discrimination"].append(dict(clock=budget,panel=panel,region=region,
                    action=action,vs=model,calibrated=left[0],baseline=right[0],improvement=gain[0],
                    lo=lo,hi=hi,wins=int((gain[1:B.START]>0).sum())))


def probability_law(data,budget,records,draws):
    # Physical probability from the innovation law. Use the identical
    # frozen action and success event under all covariance truncations.
    designs=("full","noPhase","noBand","diagonal","combined")
    risk=data["risk"]
    assert risk.shape==(N,Q.PUBLIC,5,5,3)
    for j,panel in enumerate(X.PANEL):
        z=risk[:,X.CUT[panel]]
        q=z[...,0]
        a,b=z[...,1],z[...,2]
        assert np.array_equal(a,np.broadcast_to(a[...,:1],a.shape))
        assert np.array_equal(b,np.broadcast_to(b[...,:1],b.shape))
        n=z.shape[1]
        s=(q-(a<b).astype(float))**2
        observed=data["raw_brier"][:,X.CUT[panel]]
        values=np.concatenate((s,observed),-1)
        draws_by=boot(values.reshape(N,n,-1),panel,draws).reshape(-1,5,9)
        for l,region in enumerate(T.B.REGIONS):
            for k,kind in enumerate(designs):
                info=[T.B.rankstats(*z[h,:,l,k,:].T) for h in range(N)]
                raw=np.stack([v[0]for v in info])
                a0=T.B.average(raw)
                scores=draws_by[:,l,k]
                np.testing.assert_allclose(a0[3],scores[0],rtol=1.e-10,atol=1.e-15)
                q0,w0=B.interval(scores)
                records["gaussian"].append(dict(clock=budget,panel=panel,region=region,
                    covariance=kind,n=n,success=a0[1],probability=a0[2],brier=scores[0],
                    lo=q0,hi=w0,ece=a0[4],auc=a0[5],ties=a0[6],distinct=a0[7]))
            for k,other in enumerate(designs+T.B.MODELS):
                if k==0:
                    continue
                if other in T.B.MODELS:
                    benefit=draws_by[:,l,k]-draws_by[:,l,4]
                    low,high=B.interval(benefit)
                    records["value"].append(dict(clock=budget,panel=panel,region=region,
                        vs=other,combined=draws_by[0,l,4],other=draws_by[0,l,k],
                        gain=benefit[0],lo=low,hi=high,wins=int((benefit[1:B.START]>0).sum())))
                delta=draws_by[:,l,k]-draws_by[:,l,0]
                lo,hi=B.interval(delta)
                records["uncertainty"].append(dict(clock=budget,panel=panel,region=region,
                      vs=other,improvement=delta[0],lo=lo,hi=hi,
                      wins=int((delta[1:B.START]>0).sum())))


def paired_physics(data,budget,records,draws):
    # All entries raw. Contrast mechanisms only on the fixed pilot.
    v=data["paths"]
    deep=data["deep"]
    assert v.shape==(3,len(T.KEYS),3,3,5,len(T.D.FIELDS))
    for k,policy in enumerate(R.POLICIES):
        for j,arm in enumerate(T.KEYS):
            for t,panel in enumerate(X.PANEL):
                for b,band in enumerate(T.D.BANDS):
                    for a,x in enumerate(v[k,j,t,b]):
                        records["paths"].append(dict(clock=budget,policy=policy,reader=arm,
                                    panel=panel,depth=a+1,band=band,**T.D.stats(x)))
                    if not (k==0 and arm in T.KEEP):
                        continue
                    # Array contains the average over the two deepest sites.
                    stored=deep[:,T.KEEP.index(arm),b,X.CUT[panel]]
                    np.testing.assert_allclose(stored.mean((0,1)),v[k,j,t,b,3:].mean(0)[T.COLS],
                                               rtol=1.e-8,atol=1.e-22)
    for j,panel in enumerate(X.PANEL):
        raw=deep[:,:,:,X.CUT[panel]].transpose(0,3,1,2,4)
        assert np.isfinite(raw).all()
        b=boot(raw.reshape(N,raw.shape[1],-1),panel,draws)
        z=b.reshape(-1,len(T.KEEP),3,len(T.COLS))
        get=lambda key:z[:,:,:,T.METRICS.index(key)]
        def norm(name):
            return 1.-G.ratio(get(name+"error"),get(name+"truth"))
        scores=dict(last=norm("last_"),quadrature=norm("q_"),all=norm(""),
                 alignment=G.ratio(get("q_real"),np.sqrt(get("q_truth")*get("q_pred"))),
                 phase=G.ratio(get("path_real"),get("path_mass")))
        for key,a in scores.items():
            for r,reader in enumerate(T.KEEP[1:],1):
                for h,band in enumerate(T.D.BANDS):
                    delta=a[:,0,h]-a[:,r,h]
                    lo,hi=B.interval(delta)
                    records["physics"].append(dict(clock=budget,panel=panel,metric=key,
                        band=band,vs=reader,main=a[0,0,h],compared=a[0,r,h],gain=delta[0],
                        lo=lo,hi=hi,wins=int((delta[1:B.START]>0).sum())))


def decisions(entries):
    group=entries["envelopes"]
    for budget in P.CLOCKS:
        for policy in R.POLICIES:
            testrows=[r for r in group if r["clock"]==budget and r["policy"]==policy]
            for cat in sorted({r["group"] for r in testrows}):
                passes=[]
                for family in TOTALS:
                    z=[r for r in testrows if r["group"]==cat and r["test"]==family
                       and (r["panel"]!=MACRO or r["rule"]==ENVELOPE)]
                    if not z:
                        continue
                    assert len(z)==4
                    assert z[-1]["panel"]==MACRO
                    count=sum(r["stable"] for r in z[:3])
                    passed=int(count==3 and z[-1]["stable"])
                    entries["decisions"].append(dict(clock=budget,policy=policy,endpoint=family,
                      group=cat,stablePanels=count,macro=z[-1]["gain"],lo=z[-1]["lo"],hi=z[-1]["hi"],
                      wins=z[-1]["wins"],passAll=passed))
                    passes.append(passed)
                entries["gate"].append(dict(clock=budget,policy=policy,group=cat,
                      endpoints=len(passes),passed=sum(passes),both=int(passes==[1,1])))


def read(folder,code,pin,digest,clock):
    doc=json.loads((folder/"verified.json").read_bytes())
    names=sorted(T.FILES+("choice.npy","field.npy","contrast.npy"))
    assert doc==dict(code=code,commitment=pin,packet=digest,clock=clock,
                     files={k:A.stamp(folder/k)for k in names})
    data={k[:-4]:np.load(folder/k,mmap_mode="r",allow_pickle=False)for k in names}
    S.validate(data["field"],data["contrast"],data["choice"])
    assert all(np.isfinite(p).all()for p in data.values())
    return data


def evaluate(folder,dest,code,pin,digest,draws=DRAWS):
    rows={k:[]for k in LOG}
    old=None
    for clock in P.CLOCKS:
        data=read(folder/clock,code,pin,digest,clock)
        if old is not None:
            assert np.array_equal(old["choice"],data["choice"])
            for t in ("field","contrast"):
                assert np.array_equal(old[t][...,BASE:],data[t][...,BASE:])
        for k in range(L):
            domain(rows,clock,k,data,draws)
            print("paired",clock,R.POLICIES[k],flush=True)
        reliability(rows,clock,data,draws)
        paired_physics(data,clock,rows,draws)
        probability_law(data,clock,rows,draws)
        conditional_cost(data,clock,rows,draws)
        old=data
    decisions(rows)
    for name in LOG:
        G.table(dest/(name+".csv"),rows[name])
    manifest=dict(code=code,pin=pin,packet=digest,draws=draws,
          scores={k:A.stamp(folder/k/"verified.json")for k in P.CLOCKS},
          files={k:A.stamp(dest/k)for k in FILES},counts={k:len(v)for k,v in rows.items()})
    tag=H.receipt(dest/"manifest.json",manifest)
    print(tag,manifest["counts"],flush=True)
    return tag


def package(folder,archive):
    G.archive(folder,[*FILES,"manifest.json"],archive)


def run(home,pin,archive,digest,root,output):
    # Receipt hashes and score hashes are independent of the ZIP timestamps.
    doc=Y.commitment(home,home/A.RECORD,pin)
    base=root/pin
    for b in P.CLOCKS:
        S.evaluate(home,pin,archive,digest,b,base/b)
    evaluate(base,base/"report",doc["code"],pin,digest)
    package(base/"report",output)

def conditional_cost(data,budget,rows,draws):
    # Per coefficient, in the same physical observation frame. Common
    # Jacobian of the scale and 2 pi do not affect paired changes.
    E=T.E
    for panel in X.PANEL:
        x=data["law"][:,X.CUT[panel]]
        n=x.shape[1]
        assert x.shape==(N,n,*E.W)
        costs=boot(x[...,0].reshape(N,n,-1),panel,draws).reshape(-1,*E.W[:2])
        for j,model in enumerate(E.LAW):
            for k,domain in enumerate(E.DOMAINS):
                diff=costs[:,j,k]-costs[:,0,k]
                lo,hi=B.interval(diff)
                avg=x[:,:,j,k].mean((0,1))
                np.testing.assert_allclose(avg[0],costs[0,j,k])
                rows["transport"].append(dict(clock=budget,panel=panel,zone=domain,
                    model=model,n=n,gain=diff[0],lo=lo,hi=hi,wins=int((diff[1:B.START]>0).sum()),
                    **dict(zip(E.STAT,avg))))
        u=data["pace"][:,X.CUT[panel]]
        np.testing.assert_allclose(u[...,5],data["field"][0,:,X.CUT[panel],0])
        np.testing.assert_allclose(u[...,4],data["finite"][0,:,X.CUT[panel]])
        t=u[:,:,0]
        for k,sel in [("all",t>=0.),("near",t<.1),("blend",(t>=.1)&(t<1.)),("native",t>=1.)]:
            v=u[sel]
            n=len(v)
            avg=G.ratio(v.sum(0),n)
            rows["pace"].append(dict(clock=budget,panel=panel,route=k,count=n,
                         share=n/sel.size,mix=avg[0],modelScale=avg[1],fullScale=avg[2],
                         hold=avg[3],native=avg[4],predicted=avg[5],
                         gain=100.*G.ratio(avg[4]-avg[5],avg[3])))
