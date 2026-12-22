"""After scoring only. Separate measurement mistakes from prediction mistakes.

Reconstruct actual losses of the frozen reader on all 54 choices, including
ones whose inputs were not used in the confirmatory analysis. No fitting.
Truth-informed choices are retrospective diagnostics, never valid strategies.
"""
import sys,json
from pathlib import Path
import numpy as np
import torch
from observatory.inputs import sha
from observatory.score import table
from . import model,prepare,train,decision,menu,policy,seal,infer

def ranks(x):
    return ((x[:,:,None]>x[:,None,:]).mean(-1)
            +.5*(x[:,:,None]==x[:,None,:]).mean(-1))

def correlate(a,b):
    a=a-a.mean(1,keepdims=True)
    b=b-b.mean(1,keepdims=True)
    return (a*b).mean(1)/(policy.rms(a)*policy.rms(b)).clip(1.e-16)

def summarize(t,reader,cost,chosen,expected,zero,first,norm):
    rows=np.arange(len(chosen))
    actual=cost[rows,chosen]
    best=cost.argmin(1)
    realized=(first[:,None]-cost)/norm[:,None]
    corr=correlate(ranks(expected),ranks(-cost))
    long=cost[:,48:].min(1)
    return dict(task=t,reader=reader,rank_corr=corr.mean(),
        predicted_gain=np.mean(expected[rows,chosen]),realized_gain=realized[rows,chosen].mean(),
        rank_pct=100*ranks(-cost)[rows,chosen].mean(),pilot=first.mean(),hold=zero.mean(),
        chosen=actual.mean(),uniform=cost.mean(),best_fixed_id=cost.mean(0).argmin(),
        best_fixed=cost.mean(0).min(),hindsight=cost.min(1).mean(),
        hindsight_recent=cost[:,:48].min(1).mean(),hindsight_long=long.mean(),
        n_long_wins=int((best>=48).sum()),
        hindsight_gain_vs_hold_pct=100*(1-cost.min(1).mean()/zero.mean()))

@torch.no_grad()
def run(root,report,pin,out):
    torch.set_num_threads(1)
    seal.verify(root,pin)
    doc=json.loads((report/"audit.json").read_bytes())
    if doc["pin"]!=pin or sha(report/"center.npz")!=doc["files"]["center.npz"]:
        raise ValueError("report")
    labels=json.loads((root/"responses.json").read_bytes())
    rows,values=[],[]
    for t in prepare.TASKS:
        h=prepare.load(root,t,"test")
        label=root/"labels"/(t+".npz")
        if sha(label)!=labels[t+".npz"]:
            raise ValueError("response")
        ans=prepare.read(label)
        if not np.array_equal(ans["group"],h["group"]):
            raise ValueError("order")
        y=menu.movement(ans["y"])
        n=len(y)
        q=prepare.read(infer.query(root,t,"clock"))
        chosen=q["ids"][int(q["cal_n"]):int(q["cal_n"])+n]
        expected=q["utility"]
        first=menu.select(h["x"],menu.FIRST)
        zero=policy.rms(y)
        initial=policy.rms(y-prepare.pilot(first)[0])
        norm=(zero+.03*policy.rms(first-first.mean(1,keepdims=True))).clip(1.e-8)
        inputs=[]
        for k,plan in enumerate(menu.PLANS):
            z,sd=menu.normalize(menu.select(h["x"],plan),np.full(n,k))
            z=z.astype("f4")
            inputs.append((z,prepare.features(z,k),sd))
        z,f,scale=map(np.concatenate,zip(*inputs))
        args=(torch.tensor(z),torch.arange(len(inputs)).repeat_interleave(n),torch.tensor(f))
        costs={"Transfer.Gate":[],"Transfer.Raw":[]}
        for s in range(8):
            weights=torch.load(train.paths(root,t,"Transfer",s)[0],map_location="cpu",weights_only=True)
            net=model.Reader("Transfer").eval()
            net.load_state_dict(weights["clock"])
            a,logit=net.transfer(*args)
            for k,p in (("Transfer.Gate",a*(logit.sigmoid()>.5)),("Transfer.Raw",a)):
                pred=((p@net.rot.T).numpy()*scale).reshape(len(inputs),n,16)
                costs[k].append(policy.rms(pred-y).T)
        for name,replicas in costs.items():
            cost=np.mean(replicas,0)
            row=summarize(t,name,cost,chosen,expected,zero,initial,norm)
            with np.load(report/"center.npz",allow_pickle=False) as archive:
                official=archive["clock."+t+".Active."+name]
            residual=np.abs(np.stack(replicas)[:,np.arange(n),chosen]-official)
            row.update(max_cpu_delta=residual.max(),mean_cpu_delta=residual.mean())
            if residual.mean()>1.e-6:
                raise ValueError("replay mismatch "+repr(row))
            rows.append(row)
            for i,r in enumerate(cost):
                for j,value in enumerate(r):
                    values.append(dict(task=t,reader=name,index=i,layout=j,active=int(chosen[i]==j),
                        expected=expected[i,j],error=value,hold=zero[i],pilot=initial[i],norm=norm[i]))
    out.mkdir(exist_ok=False)
    table(out/"summary.csv",rows)
    table(out/"actions.csv",values)
    (out/"audit.json").write_text(json.dumps(dict(pin=pin,code=sha(Path(__file__)),
        files={name:sha(out/name)for name in ("summary.csv","actions.csv")}),sort_keys=True)+"\n")
    print("exploratory",len(values),flush=True)

if __name__=="__main__":
    run(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3],Path(sys.argv[4]))
