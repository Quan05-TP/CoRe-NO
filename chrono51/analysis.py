"""Paired comparison of all layouts and readers on the same signed change."""
from collections import defaultdict
import csv
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from . import audit as A,forward as F,runner as U,statistics as Z
G=U.G

DRAWS=10000
FIRST=9
N=len(F.ALL)
IDS=[(p,k)for p in U.LAYOUTS for k in F.ALL]
I=IDS.index(("Cross",F.PROPOSAL))
ZERO=IDS.index(("Cross","Hold"))
POOLS={
 "same":[i for i,(p,k)in enumerate(IDS)if p=="Cross" and k in F.PLAIN],
 "h50":[i for i,(p,k)in enumerate(IDS)if k in F.PLAIN and k not in ("Lift","Unblocked")],
 "previous":[i for i,(p,k)in enumerate(IDS)if k in F.PLAIN and k not in ("GroupDeep","OddDeep","Concord","Plain","NoSign","Vector","OrbitFlow","Folded","SignedTrunk","DeepWide","Lift","Unblocked")],
 "strong":[i for i,(p,k)in enumerate(IDS)if k in F.PLAIN and k not in ("Plain","NoSign","Vector","OrbitFlow","Folded","SignedTrunk","DeepWide","Lift","Unblocked")],
 "h49":[i for i,(p,k)in enumerate(IDS)if k in F.PLAIN and k not in ("OrbitFlow","Folded","SignedTrunk","DeepWide","Lift","Unblocked")],
 "neural":[i for i,(p,k)in enumerate(IDS)if p=="Cross"and k in G.BASIC],
 "kernel":[i for i,(p,k)in enumerate(IDS)if p=="Cross"and k in F.N.TYPES],
 "library":[i for i,(p,k)in enumerate(IDS)if p=="Cross"and k in F.ANALYTIC],
 "variants":[i for i,(p,k)in enumerate(IDS)if p=="Cross"and k in F.RIVALS],
 "all":[i for i,(p,k)in enumerate(IDS)if k in F.RIVALS],
 "alternative":[i for i in range(len(IDS))if i!=I],
}
assert all(len(a)>0 and I not in a for a in POOLS.values())
assert len(POOLS["same"])==33 and len(POOLS["h50"])==31 and len(POOLS["previous"])==21 and len(POOLS["strong"])==24


def div(a,b):
    return np.divide(a,b,out=np.full(np.broadcast(a,b).shape,np.nan),where=np.asarray(b)!=0.)


def draw(r,n):
    return r.multinomial(n,np.full(n,1./n),size=DRAWS)


def paired(x,seeds,units):
    # x is [seed, method, unit]. Ratios use total error, preserving
    # the relative amplitude and number of episodes in each unit.
    s,m,n=x.shape
    assert (s,m)==(8,len(IDS))and (units is None)==(n==1)
    r=np.empty((FIRST+(0 if n==1 else DRAWS),m))
    r[1:FIRST]=x.sum(-1)
    r[0]=r[1:FIRST].mean(0)
    if units is not None:
        assert seeds.shape==(DRAWS,s)and units.shape==(DRAWS,n)
        block=x.transpose(0,2,1).reshape(s*n,m)
        for start in range(0,DRAWS,128):
            stop=min(start+128,DRAWS)
            weights=(seeds[start:stop,:,None]*units[start:stop,None,:]).astype(float)
            r[FIRST+start:FIRST+stop]=weights.reshape(-1,s*n)@block/s
        np.testing.assert_allclose(r[FIRST:,ZERO],units@x[0,ZERO],rtol=1.e-11,atol=0.)
    assert (r[:,ZERO]>0).all()
    return r/r[:,ZERO,None]


def gain(a,b):
    z=100.*(1.-div(a,b))
    boot=z[FIRST:]
    replicates=len(boot)==DRAWS and np.isfinite(boot).all()
    low,high=np.quantile(boot,[.025,.975])if replicates else (np.nan,np.nan)
    positive=int((z[1:FIRST]>0).sum())
    return dict(risk=a[0],ref=b[0],gain=z[0],wins=positive,lo=low,hi=high,
        passClock=int(replicates and positive==8 and low>0. and z[0]>0.))


def write(dest,name,rows):
    dest.mkdir(exist_ok=True,parents=True)
    path=dest/(name+".csv")
    def fmt(v):
        if isinstance(v,(float,np.floating)):
            return format(v,".11g")if np.isfinite(v)else ""
        return v
    with path.open("w",encoding="utf8",newline="")as f:
        out=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        out.writeheader()
        for row in rows:out.writerow({k:fmt(v)for k,v in row.items()})


def leader(z,idx):
    y=z[:,idx]
    return ".".join(IDS[idx[y[0].argmin()]]),y.min(1)


class Study:
    def __init__(self,key,index,d):
        Z.validate(key,index,d)
        self.key=key
        self.index=index
        self.data=d
        self.rows=defaultdict(list)
        self.panel=Z.PANELS[key]
        self.mult=Z.MULT[key]
        self.starts=np.cumsum((0,)+self.mult)
        r=np.random.default_rng(465378)
        self.seeds=draw(r,8)
        self.draws={n:draw(r,n)for n in sorted(set(self.mult))if n>1}
        if key=="Archive":
            groups=index["groups"]
            assert [x[1:]for x in groups[4:16]]==[x[1:]for x in groups[16:28]]

    def emit(self,name,row):
        self.rows[name].append(dict(archive=self.key,**row))

    def metrics(self,meta,z,local=None):
        main=z[:,I]
        for label,idx in POOLS.items():
            if local is None:
                name,values=leader(z,idx)
                rule="common"
            else:
                best=[leader(t,idx)for t in local]
                name="|".join(k for k,_ in best)
                values=(2*best[0][1]+best[1][1]+best[2][1])/4. if len(local)==3 else (best[0][1]+best[1][1])/2.
                rule="panel"
            info=dict(**meta,rule=rule,pool=label,winner=name)
            self.emit("leaders",dict(**info,**gain(main,values)))
            for j,seed in enumerate(G.SEEDS,1):
                self.emit("seeds",dict(**info,seed=seed,risk=main[j],ref=values[j],
                                      gain=100.*(1.-div(main[j],values[j]))))
        if local is not None:return
        for i,(p,k) in enumerate(IDS):
            self.emit("pairs",dict(**meta,layout=p,method=k,**gain(main,z[:,i])))
        for p in U.LAYOUTS:
            proposal=z[:,IDS.index((p,F.PROPOSAL))]
            name,values=leader(z,[IDS.index((p,k))for k in F.PLAIN])
            self.emit("layouts",dict(**meta,layout=p,competitor=name,**gain(proposal,values)))

    def angles(self,c,h,j,meta):
        for l,p in enumerate(U.LAYOUTS):
            q=self.data["meter"][c,:,l,h,j]
            a=dict(zip(Z.METERS,q.mean(0)))
            u=self.data["direction"][c,:,l,h,j].mean(0)
            count=a["n"]
            for k,(amp,dot,power,aligned,wins)in zip(F.ALL,u):
                self.emit("direction",dict(**meta,layout=p,method=k,win=wins/count,
                    aligned=aligned/count,amplitude=amp/a["truth"],slope=div(dot,power),
                    pooledCosine=div(dot,np.sqrt(power*a["y2"])),squaredRisk=1.+(power-2*dot)/a["y2"]))
            z=q[:,4]
            self.emit("calibration",dict(**meta,layout=p,n=int(count),wins=a["wins"]/count,
                predicted=a["predicted"],brier=a["brier"],auc=z[z>=0].mean()if (z>=0).any()else np.nan,
                opposed=div(a["opposed"],a["harm"]),meanSkill=a["meanSkill"],estimate=a["estimated"],
                alignment=a["alignment"],regret=a["regret"],cosine=a["angle"],zero=int(a["zero"])))
            self.emit("ordering",dict(**meta,layout=p,n=int(count),middle=a["middle"],
                      strength=a["gate"],accuracy=a["accuracy"],logloss=a["orderLoss"],
                      natImprovement=np.log(3.)-a["orderLoss"]))
            x=self.data["cut"][c,:,l,h,j].mean(0)
            for tag,arr in zip(("probability","skill","adjusted","alignment"),x):
                for cut,(n,e,y,w,f,g)in zip(Z.CUTS,arr):
                    self.emit("selective",dict(**meta,layout=p,selector=tag,fraction=cut,n=int(n),
                        wins=w/n,predicted=f/n,accepted=g/n,risk=div(e,y),
                        riskWithHold=(a["truth"]-y+e)/a["truth"]))

    def spectra(self,h):
        s=self.data["bands"][:,h]
        sections=[(tag,-1,-1,sum(x[2]for x in self.index["groups"][a:b]),s[:,:,a:b].sum(2))
                  for tag,a,b in zip(self.panel,self.starts,self.starts[1:])]
        sections.extend((*desc,s[:,:,j]) for j,desc in enumerate(self.index["strata"],len(self.index["groups"])))
        for tag,col,value,count,part in sections:
            for l,p in enumerate(U.LAYOUTS):
                for name,data in zip(F.ALL,part[l]):
                    if col!=-1 and name not in (F.PROPOSAL,"TraceJ0","Witness","DirectMix","NoPotential",
                                                "FullAKR","DeepONet","Plain","NoOrder","GroupDeep","Vector","SignedTrunk","OpenPath","OrbitFlow"):continue
                    for band,(dot,power,truth)in zip(Z.BANDS,data):
                        self.emit("spectra",dict(delay=h,panel=tag,column=col,value=value,n=count,
                            layout=p,method=name,band=band,truth=truth,p2=power,dot=dot,
                            mass=div(truth,data[:,2].sum()),slope=div(dot,power),
                            pooledCosine=div(dot,np.sqrt(power*truth)),
                            squaredGain=div(2.*dot-power,truth),
                            contribution=div(2.*dot-power,data[:,2].sum())))

    def one(self,c,h):
        base=dict(clock=G.CLOCKS[c],delay=h)
        v=self.data["cost"][c,:,:,h].reshape(8,len(IDS),-1)
        panels=[]
        for j,tag in enumerate(self.panel):
            a=v[:,:,self.starts[j]:self.starts[j+1]]
            z=paired(a,self.seeds,self.draws.get(self.mult[j]))
            panels.append(z)
            meta=dict(**base,panel=tag)
            self.metrics(meta,z)
            self.angles(c,h,j,meta)
        if self.key=="Archive":
            z=(panels[0]*2.+panels[1]+panels[2])/4.
            meta=dict(**base,panel="Combined")
            self.metrics(meta,z)
            self.metrics(meta,z,panels)
        if self.key in ("Stages","Pressure","Porous"):
            labels=self.index["groups"]
            n=self.mult[0]
            assert [x[1:]for x in labels[:n]]==[x[1:]for x in labels[n:]]
            z=(panels[0]+panels[1])/2.
            meta=dict(**base,panel={"Pressure":"Waves","Porous":"Thermal","Stages":"Movies"}[self.key])
            self.metrics(meta,z)
            self.metrics(meta,z,panels)
        for j,(tag,col,value,count)in enumerate(self.index["strata"],len(self.index["groups"])):
            a=v[:,:,j].mean(0)
            main=a[I]
            hold=a[ZERO]
            for label in ("same","strong","previous"):
                name,risk=leader(a[None],POOLS[label])
                self.emit("strata",dict(**base,panel=tag,column=col,value=value,n=count,
                    pool=label,risk=div(main,hold),ref=div(risk[0],hold),leader=name,
                    gain=100.*(1.-div(main,risk[0])),openPath=div(a[F.ALL.index("OpenPath")],hold),
                    noPotential=div(a[F.ALL.index("NoPotential")],hold),trace=div(a[F.ALL.index("Trace")],hold)))

    def report(self,dest):
        with threadpool_limits(1):
            for h in range(3):self.spectra(h)
            for c in range(2):
                for h in range(3):self.one(c,h)
        score={}
        for a in self.rows["leaders"]:
            cols={k:a[k]for k in ("delay","panel","rule","pool")}
            score.setdefault(tuple(cols.values()),dict(cols))[a["clock"]]=a["passClock"]
        for row in score.values():
            self.emit("decision",dict(**row,replicated=int(self.key in ("Archive","Stages","Pressure","Porous")),
                                      positive=row["fixed"]*row["time"]))
        for name,rows in self.rows.items():write(dest,name,rows)
        return self.rows


def timings(dest,r):
    fits=r["training"]["fits"]
    records=[]
    for k,t in sorted(fits.items()):
        p,m,s=k.split("_")
        a=t["clock"]
        assert int(s)==t["slot"]and m in F.LEARNED
        records.append(dict(layout=p,method=m,seed=a["seed"],steps=a["used"]["time"][0],
                    clock=a["used"]["time"][1],fixed=a["used"]["fixed"][1],
                    parameters=a["parameters"],peak=t["peak"],total=t["total"],setup=a["setup"],
                    seconds=t["seconds"]))
    write(dest,"training",records)
    outputs=[]
    for k,v in sorted(r["files"].items()):
        # The three delay-specific fits count against the same time cap.
        a=v.get("fit",[])
        outputs.append(dict(layout=v["layout"],method=v["method"],seed=v["slot"],clock=v["clock"],
              seconds=v["seconds"],setup=v.get("setup",0.),fitTotal=sum(a),
              over=int(sum(a)>G.BUDGET["limit"])))
    write(dest,"timing",outputs)


def run(file,digest,root):
    h,d=A.receive(file,digest)
    key=h["record"]["archive"]["archive"]
    dest=root/key
    result=Study(key,h["index"],d).report(dest)
    timings(dest,h["record"])
    header=dict(key=key,digest=digest,commitment=h["commitment"],target=h["target"],
        inputs=h["record"]["archive"]["inputs"],sources=h["fields"].get("index",{}))
    A.R.put(dest/"manifest.json",A.R.encode(header)+b"\n")
    for row in result["leaders"]:
        if row["clock"]=="time" and row["pool"]=="same"and (row["rule"]=="panel"or row["panel"]not in ("Combined","Movies","Waves","Thermal")):
            print(row["panel"],row["delay"],round(row["risk"],5),row["winner"],round(row["gain"],3))


if __name__=="__main__":
    import sys
    run(Path(sys.argv[1]),sys.argv[2],Path(sys.argv[3]))
