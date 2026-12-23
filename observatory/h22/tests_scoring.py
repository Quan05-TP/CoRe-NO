"""Synthetic end-to-end experiment in a new temporary directory.

No deployment data and no credential or hardware access. Keep the
physical roster, cluster sizes, shuffle, central crop, two information
policies, paired scoring, prediction receipts and changes of budget.
Reduce the number of model names, training replicates and bootstraps.
"""
import tempfile,unittest,io,json,contextlib,csv
from pathlib import Path
from unittest.mock import patch
from hashlib import sha256
import numpy as np
from . import (tournament as T,outcomes as P,run as U,compare as B,select as D,lock,
            panel,shards,frozen,decisions,direction,channel,recover,paired_risk as R)
from ..h19 import convection

def fixtures(top,rng):
    folder=top/"blind"
    folder.mkdir()
    refs=top/"sealed"
    manifests=[]
    responses=[]
    exteriors=[]
    perms=(P.reserve.perm(),P.outgroup.perm(),P.turbulent.perm())
    a,b,t=np.transpose(P.stream.GRID)
    for roster,name,manifest,perm in zip(P.rosters(),("cohort","outgroup","turbulent"),
                                       panel.MANIFESTS,perms):
        items=[]
        values=[]
        for key,i,n in roster:
            frames=rng.standard_normal((n,15,20,20)).astype("<f4")
            convection.save(refs,key,i,frames)
            meta=json.loads((refs/key/"proof"/(str(i)+".json")).read_bytes())
            items.append(dict(key=key,index=i,n=n,meta=meta))
            values.append(frames[:,12+t,a,b])
            increment=frames[:,1:,5:15,5:15]-frames[:,:-1,5:15,5:15]
            responses.append(increment[:,[-6,-4,-3,-2,-1]].reshape(n,500))
        path=refs/(name+".json")
        D.dump(path,dict(entries=items))
        label,table,n,_=manifest
        x=np.vstack(values)[perm]
        assert n==len(x)
        exteriors.append(x)
        np.savez(folder/table,x=x)
        D.dump(folder/label,dict(n=n,cohort=panel.digest(path),table=panel.digest(folder/table)))
        manifests.append((label,table,n,panel.digest(folder/label)))
    a=np.vstack(exteriors)[panel.permutation()]
    r=np.vstack(responses)[P.indices()]
    return manifests,a,r

def fitrow(arm,mode,seed):
    return dict(arm=arm,mode=mode,seed=seed,steps=B.FIXED,chosen=B.FIXED,
                checks=[[B.FIXED,1.,.7,[.7]*16]],peak=0,device="synthetic",slot=0,
                hist=[21.,14.,-.5,-1.,13.,9.],early=[13.,10.,.2,.1,9.,10.],
                fixed_steps=B.FIXED,cap=B.CAP,batch=B.BATCH,lr=B.LR,
                funding=1.,inference=.1,calibration=.1,auxiliary=.1,intervention=.1)

def forecasts(root,nom,x,y,rng):
    # Everything in this function is a fixture with known synthetic errors.
    # They are not training results. The receipt is of the synthetic panel.
    z=rng.normal(size=len(x))
    for key,q in P.groups().items():
        if key in P.MAIN:
            z[q[0].ravel()]=-1.
            z[q[1].ravel()]=1.
    choice=(z>0).astype(int)
    receipt=np.stack(list(P.stream.IDS.values()))[choice]
    U.record(root/"policy.json",dict(pin=T.policy.PIN),dict(choice=choice,gain=z,receipt=receipt),nom)
    (root/"analytic").mkdir()
    for layout in B.MODES:
        for key in B.M.ANALYTIC:
            keys=("SupportAKR","SupportRidge","SupportKRR")if key=="Support"else(key,)
            pred={k:(np.zeros_like(y[:,P.CENTER])if k=="Hold"else
                            -.1*y[:,P.CENTER])for k in keys}
            pred.update({U.I.PREFIX+k:(np.zeros(U.I.SHAPE)if k=="Hold"else
                         rng.normal(size=U.I.SHAPE))for k in keys})
            U.record(root/"analytic"/(layout+"_"+key+".json"),
                      dict(mode=layout,arm=key,elapsed=.1,intervention=.1),pred,nom)
    (root/"trial").mkdir()
    for seed,layout,arm in U.cases():
        s=.02 if arm==D.CANDIDATES[0]else .45
        v={k:rng.standard_normal(shape).astype("f4")for k,shape in lock.outputs(arm).items()}
        # The expanded contest includes both static versions of the
        # nominee. Give the preferred layout smaller synthetic error
        # at each row so that routing also wins in this fixture.
        active=choice==B.MODES.index(layout)
        delta=np.where(active,.004,.11)[:,None] if s<.1 else s
        t=delta*v["pred"]+y[:,P.CENTER]
        v["pred"]=t
        v["early"]=-t if arm==D.CANDIDATES[0]else t*.5
        v["cal"][:]=[.6,.3,.28,.18,.9,.75]
        if "fields"in v:v["fields"][:,0,P.CENTER]=t
        if "components"in v:v["components"][:,-1]=0.
        if "bound"in v:v["bound"][:]=0.
        if "r"in v:v["r"][:]=np.arange(1,14)*.06
        if "force"in v:
            c=v["force"]
            c[:,:16]=t
            c[:,16]=c[:,21]=abs(t.mean(1))
            c[:,17]=c[:,22]=t.std(1)
            c[:,23]=1.
        f=root/"trial"/(D.name(seed,layout,arm)+".json")
        U.record(f,fitrow(arm,layout,seed),v,nom)
    return choice,z,receipt

def simulation():
    import torch
    torch.set_num_threads(1)
    rng=np.random.default_rng(92459)
    with contextlib.ExitStack()as ctx:
        top=Path(ctx.enter_context(tempfile.TemporaryDirectory()))
        assert not any(top.iterdir())
        manifests,x,y=fixtures(top,rng)
        pin=sha256(x.tobytes()).hexdigest()
        assert pin!=panel.PANEL
        use=lambda obj,**kw:ctx.enter_context(patch.multiple(obj,**kw))
        use(panel,PANEL=pin,MANIFESTS=manifests)
        # Two real seeds for exercising paired inference. The synthetic
        # champion wins every panel at the time cap, loses at fixed work.
        arms=("Balance","Aligned.Radius","Revelation","Sharing","Polarity")
        use(B,NEURAL=arms,SEEDS=B.SEEDS[:2])
        use(D,SCREEN=arms,CANDIDATES=arms[:2],MONITORS=arms[2:])
        use(U,FIELDS=arms,BALANCED=("Balance",),EXTENDED=("Balance",),
               RADIAL=("Aligned.Radius",),ORDERED=("Revelation",),POLAR=("Polarity",))
        use(T,BASE=("Hold","Trace","Sharing"))
        stock="8"*64
        root=top/"trial22"
        root.mkdir()
        inv=frozen.inspect(root,stock)
        shards.allocation(root/"allocation.json",1)
        (root/"dev").mkdir()
        for arm in arms:
            for mode in B.MODES:
                for seed in B.XSEEDS:
                    d=fitrow(arm,mode,seed)
                    d["inventory"]=inv
                    D.dump(root/"dev"/(D.name(seed,mode,arm)+".json"),d)
        nom=D.finish(root,stock,1)
        choice,g,receipt=forecasts(root,nom,x,y,rng)
        lock.seal(root,nom)
        lockpin=panel.digest(root/"seal.json")
        # The CPU scoring code must reject a wrong receipt even here.
        with unittest.TestCase().assertRaises(ValueError):
            P.load(root,"1"*64,top/"sealed",top/"blind")
        X,Y,groups=P.load(root,lockpin,top/"sealed",top/"blind")
        np.testing.assert_array_equal(X,x)
        np.testing.assert_array_equal(Y,y)
        np.testing.assert_array_equal(np.sort(np.concatenate([a.flatten()for a in groups.values()])),
                                     np.arange(len(x)))
        # No external numerical bank or probe files required for this
        # temporary case. Retain the complete record and routing checks.
        use(U.supply,check=lambda *args:None)
        use(T.policy,fit=lambda *args:None,acquire=lambda m,u:
            (choice,g,np.take_along_axis(u,receipt,axis=1),receipt))
        comp=R.compare
        def subset(*args,**kwargs):
            kwargs["reps"]=32
            return comp(*args,**kwargs)
        use(R,compare=subset)
        out=top/"results"
        T.score(root,lockpin,out,top)
        T.replay(out,reps=32)
        with (out/"main.csv").open()as f:
            rows=list(csv.DictReader(f))
        for v in rows:
            expected=int(v["budget"]=="timed")
            assert int(v["pass_rule"])==expected,v
        for module in (direction,recover,decisions,channel):
            module.score(root,lockpin,out,top)
        from . import sensitivity,pairbound
        pairbound.score(root,lockpin,out,top)
        values=[rng.normal(size=(n,16))for n in U.I.ROWS]
        sensitivity.evaluate(root,out,values,T.roster(arms[0]),32)
        for name in ("neighbors","ambiguity","conflicts","witnesses",
                "intervention","sensitivity","probe_runtime",
                "acquire","main","risk","runtime","closed","prob","decision","bins",
                "rays","spectrum","direction","texture","actions","quadrature","force",
                "reveals","polarity","signed","moments"):
            with (out/(name+".csv")).open()as f:
                rows=list(csv.DictReader(f))
            assert rows and all("nan"not in r.values() for r in rows),name
        # After scoring a single bit of prediction corruption is fatal.
        bad=root/"policy.npz"
        with bad.open("ab")as f:f.write(b"X")
        with unittest.TestCase().assertRaises(ValueError):lock.verify(root,lockpin)
        return len(groups),len(x)

class FullStack(unittest.TestCase):
    def test_synthetic(self):
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(simulation(),(7,1231))

if __name__=="__main__":print("synthetic smoke",simulation())
