"""Verify every pre-score artifact and lock the inventory before response access."""
from pathlib import Path
import sys,json
import numpy as np
from observatory import stats,inputs
from observatory.inputs import sha
from . import train,model,prepare,infer,menu,policy,trace,propagation
from observatory.h13 import calibration,regression,legacy
from evolve import net,controls
from chronos import kernel
from latent import bank
from candidate import physics
from pathway import cone
from subspace import physical
from ident import neural

CODE=("PROTOCOL.md","train.py","prepare.py","menu.py","policy.py","laws.py","decision.py",
      "model.py","propagation.py","trace.py","stage.py","infer.py","seal.py","score.py","run.sh")
DEPS=(regression,legacy,calibration,policy.previous,policy.previous.laws,menu.old,stats,inputs,inputs.design,net,controls,kernel,bank,physics,cone,physical,neural,
      legacy.prepare,legacy.prepare.moments,sys.modules[train.setup.__module__])
TOTAL=2+8+2*6+352+32


def check(root):
    files={}
    def record(p):
        files[p.relative_to(root).as_posix()]=s=sha(p)
        return s
    inv=root/"inventory.json"
    record(inv)
    record(root/"responses.json")
    active=json.loads(inv.read_bytes())
    expected={t+"."+k+".npz" for t in prepare.TASKS for k in
              prepare.N}
    if set(active)!=expected:
        raise ValueError("inputs")
    for name in expected:
        if record(root/"data"/name)!=active[name]:
            raise ValueError(name)
    for t in prepare.TASKS:
        manifest=root/"manifests"/(t+".json")
        record(manifest)
        used={u+"."+k+".npz" for u in prepare.TRAINING[t] for k in ("train","val","cal")}
        if json.loads(manifest.read_bytes())!={k:active[k] for k in used}:
            raise ValueError("input manifest changed")
        c=root/"cache"/(t+".npz")
        record(c)
        digest={}
        h=prepare.load(root,t,"test")
        n=prepare.TEST[t]
        for b in infer.BUDGETS:
            q=infer.query(root,t,b)
            digest[b]=record(q)
            batch=prepare.read(q)
            count=int(batch["cal_n"])
            path=root/"policies"/(t+"."+b+".npz")
            record(path)
            saved=prepare.read(path)
            if saved["delta"].shape!=(count,prepare.PLANS):
                raise ValueError("invalid reward")
            if not np.array_equal(batch["group"],h["group"]) or not np.array_equal(batch["block"],h["block"]):
                raise ValueError("ids")
            first=menu.select(h["x"],menu.FIRST)
            r=policy.Policy.__new__(policy.Policy)
            r.x,r.delta,r.fixed=saved["features"],saved["delta"],int(saved["fixed"])
            cache=prepare.read(c)
            tr={k:cache[k][:,:prepare.N["train"]] for k in ("y","sd","feat")}
            tr["first"]=cache["first"][:prepare.N["train"]]
            old=policy.reference(first,tr)
            actual,gain=r.choose(first,policy.laws.pilot_features(first)[1],old)
            if not np.allclose(gain,batch["utility"],atol=1.e-10):
                raise ValueError("utility")
            for j,action in enumerate(menu.POLICIES):
                a=slice(j*(n+count)+count,(j+1)*(n+count))
                ids=batch["ids"][a]
                if not np.array_equal(actual[j],ids):
                    raise ValueError("selection")
                z=menu.select(h["x"],menu.PLANS[ids])
                z,sd=menu.normalize(z,ids)
                if not (np.array_equal(z.astype("f4"),batch["z"][a])
                        and np.array_equal(sd,batch["sd"][a])):
                    raise ValueError("mismatched measurements")
        for slot in range(8):
            stem=root/"pred"/f"{t}.{slot}"
            f=Path(str(stem)+".npz")
            j=Path(str(stem)+".json")
            record(j)
            doc=json.loads(j.read_bytes())
            if (record(f)!=doc["sha"] or doc["query"]!=digest or doc["task"]!=t or doc["slot"]!=slot):
                raise ValueError(f)
            z=prepare.read(f)
            if len(z)!=52 or any(a.shape!=(len(menu.POLICIES),n,16) or not np.isfinite(a).all() for a in z.values()):
                raise ValueError("predictions")
            for arm in model.ARMS:
                r=train.receipt(root,t,arm,slot)
                if tuple(a[0] for a in r["checks"][:7])!=train.STEPS:
                    raise ValueError("validation schedule")
                for path in train.paths(root,t,arm,slot):
                    record(path)
                for b,size in (("steps",7),("clock",10)):
                    m=doc["results"][b+"."+arm]
                    step=min(r["checks"][:size],key=lambda a:a[2])[0]
                    if m["sha"]!=r["sha"] or step!=r[b+"_step"] or m["step"]!=step:
                        raise ValueError("selection")
                    for a in infer.variants(arm):
                        if b+"."+arm+"."+a not in z:
                            raise ValueError("missing action")
    if len(files)!=TOTAL:
        raise ValueError(len(files))
    return dict(files=files,code={k:sha(Path(__file__).with_name(k)) for k in CODE},
                deps={m.__name__:sha(m.__file__)for m in DEPS})


def verify(root,pin):
    f=root/"seal.json"
    if sha(f)!=pin or check(root)!=json.loads(f.read_bytes()):
        raise ValueError("prediction lock")


def freeze(root):
    if (root/"labels").exists():
        raise ValueError("labels")
    data=check(root)
    f=root/"seal.json"
    with f.open("x") as fp:
        json.dump(data,fp,indent=2,sort_keys=True)
    return sha(f)


if __name__=="__main__":
    print(freeze(Path(sys.argv[1])))
