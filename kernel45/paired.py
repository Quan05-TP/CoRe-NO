"""Compare Evolve with all previously scored methods, without re-fitting.

Each row is normalized by the pooled Hold risk of the same bootstrap
draw. Comparator selection is performed afresh within that draw.
"""
from collections import defaultdict
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from design43 import bootstrap as K,report as T
from . import reduce as E,protocol as P

ORIGIN={"h43":"design43","h44":"alias44"}
HEAD=E.NOMINEE


def groups(g):
    a=E.SETS[g].A
    matched=tuple(n for n in E.names(g) if n.endswith(".AtEvolve"))
    practical=a.METHODS+P.STATIC
    competing=tuple(k+"."+a for k in P.FIT[1:]for a in P.columns(k))
    return dict(practical=practical,original=a.POOLS["practical"],same=matched,
                extended=practical+competing,robust=P.STATIC,trace=("Trace",),
                hold=("Hold",),old=(a.NOMINEE,),fixed=a.POOLS["fixed"]+P.STATIC,
                single=tuple(P.PRIMARY+"."+str(k)for k in range(4)),
                open=(P.PRIMARY+".Open",),base=(P.PRIMARY+".Only",))


def sample(x,seeds,units,zero,batch=192):
    s,m,n=x.shape
    assert s==8 and units.shape==(K.A.DRAWS,n)
    assert seeds.shape==(K.A.DRAWS,s)and np.isfinite(x).all()
    r=np.empty((K.N,m))
    r[1:K.FIRST]=x.sum(2)
    r[0]=r[1:K.FIRST].mean(0)
    mat=np.ascontiguousarray(x.transpose(0,2,1)).reshape(s*n,m)
    for j in range(0,K.A.DRAWS,batch):
        w=seeds[j:j+batch,:,None]*units[j:j+batch,None,:]
        r[K.FIRST+j:K.FIRST+j+len(w)]=(w.reshape(-1,s*n).astype(float)@mat)/s
    assert np.allclose(r[:,zero],np.r_[np.full(K.FIRST,r[0,zero]),units@x[0,zero]],rtol=1.e-11,atol=0.)
    return K.divide(r,r[:,zero:zero+1])


class Compare:
    def __init__(self,g,index,old,new):
        self.g=g
        self.s=s=E.SETS[g]
        self.a=s.A
        self.index=index
        self.labels=s.ALL+E.names(g)
        self.pos={k:i for i,k in enumerate(self.labels)}
        assert len(self.pos)==len(self.labels)
        self.zero=self.pos["Hold"]
        self.main=self.pos[HEAD]
        self.data={k:np.concatenate([old[k],new[k]],2) for k in ("cluster","slice")}
        self.ids={k:[self.pos[m]for m in methods]for k,methods in groups(g).items()}
        assert all(self.main not in ids and len(ids)==len(set(ids))for ids in self.ids.values())
        self.new=new
        self.rows=defaultdict(list)

    def emit(self,name,row):
        self.rows[name].append(dict(archive=self.g,**row))

    def best(self,z):
        out={}
        for name,ids in self.ids.items():
            v=z[:,ids]
            winner=self.labels[ids[v[0].argmin()]]if np.isfinite(v[0]).all()else ""
            out[name]=(winner,v.min(1))
        return out

    def compare(self,meta,z,rule,leaders):
        main=z[:,self.main]
        for name,(winner,ref) in leaders.items():
            stats=K.compare(main,ref)
            info=dict(**meta,rule=rule,pool=name,winner=winner)
            self.emit("envelopes",dict(**info,**stats))
            for j,seed in enumerate(P.SEEDS,1):
                self.emit("seed",dict(**info,seed=seed,risk=main[j],ref=ref[j],gain=K.gain(main[j],ref[j])))
        if rule=="common":return
        for i,k in enumerate(self.labels):
            self.emit("paired",dict(**meta,method=k,**K.compare(main,z[:,i])))

    def units(self,meta,cost,n):
        # All unit estimates use a single winner from the whole panel.
        avg=cost.mean(0)
        leaders=self.best(avg.sum(1)[None])
        for i,b in enumerate(n):
            v=avg[:,i]
            z=v[self.main]
            row=dict(**meta,unit=i,n=int(b),rms=z/b,hold=v[self.zero]/b,skill=K.gain(z,v[self.zero]))
            for pool in ("practical","same","robust","extended"):
                key=leaders[pool][0]
                value=v[self.pos[key]]if key else np.nan
                row.update({pool:key,pool+"Gain":K.gain(z,value)})
            self.emit("units",row)

    def calculate(self):
        a=self.a
        assert a.DRAWS==K.A.DRAWS
        for b,clock in enumerate(P.CLOCKS):
            gen=np.random.default_rng(a.BSS)
            seeds=K.draw(gen,8)
            vals={}
            best={}
            for j,(name,n)in enumerate(zip(a.PANELS,a.GROUPS)):
                if self.g!="h44" or j<2:unit=K.draw(gen,n)
                l,r=self.index.starts[j:j+2]
                cost=self.data["cluster"][b,:,:,l:r]
                z=sample(cost,seeds,unit,self.zero)
                exact=cost.sum((0,2))
                np.testing.assert_allclose(z[0],K.divide(exact,exact[self.zero]))
                meta=dict(clock=clock,panel=name,replicated=int(n>1))
                self.units(meta,cost,self.index.count[l:r])
                vals[name]=z
                best[name]=self.best(z)
                self.compare(meta,z,"panel",best[name])
            for title,panels in a.PANEL_GROUPS.items():
                repeated=all(a.GROUPS[a.PANELS.index(p)]>1 for p in panels)
                meta=dict(clock=clock,panel=title,replicated=int(repeated))
                pool=K.average([vals[p] for p in panels])
                joint=self.best(pool)
                per={}
                for k in self.ids:
                    w=[best[p][k] for p in panels]
                    per[k]=("|".join(q[0]for q in w),K.average([q[1]for q in w]))
                    assert np.all(np.nan_to_num(joint[k][1]-per[k][1])>=-1.e-11)
                self.compare(meta,pool,"common",joint)
                self.compare(meta,pool,"perPanel",per)
            del vals,best
            for j,(panel,gap,width)in enumerate(self.index.strata):
                sums=self.data["slice"][b,:,:,j]
                avg=sums.mean(0)
                z=K.divide(avg,avg[self.zero])
                for k,(key,ref) in self.best(z[None]).items():
                    main=z[self.main]
                    self.emit("strata",dict(clock=clock,panel=a.PANELS[panel],
                            strideOrStart=int(gap),sizeCode=int(width),n=int(self.index.tally[j]),
                            pool=k,winner=key,risk=main,ref=ref[0],gain=K.gain(main,ref[0])))
        grouped=defaultdict(list)
        for row in self.rows["envelopes"]:
            grouped[row["panel"],row["rule"],row["pool"]].append(row)
        for (p,j,k),rr in grouped.items():
            assert [r["clock"]for r in rr]==list(P.CLOCKS)
            passed=all(r["pass95"] for r in rr)
            self.emit("decision",dict(panel=p,rule=j,pool=k,replicated=rr[0]["replicated"],
               fixed=rr[0]["gain"],time=rr[1]["gain"],both=int(passed),stable=int(passed and rr[0]["replicated"])))
        return self.rows
