"""Verify every pre-score artifact and lock the inventory before response access."""
from pathlib import Path
import sys,json
import numpy as np
from observatory import stats,inputs
from observatory.inputs import sha
from . import train,model,prepare,infer,menu,policy,calibration,trace,regression,legacy
from evolve import net,controls
from chronos import kernel
from latent import bank
from candidate import physics
from pathway import cone
from subspace import physical
from ident import neural

CODE=("PROTOCOL.md","train.py","prepare.py","menu.py","policy.py","laws.py","legacy.py",
      "model.py","regression.py","trace.py","calibration.py","infer.py","seal.py","score.py","run.sh")
DEPS=(stats,inputs,inputs.design,net,controls,kernel,bank,physics,cone,physical,neural,
      legacy.prepare,legacy.prepare.moments,sys.modules[train.setup.__module__])
TOTAL=2+9+9+480+48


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
              (("test",) if t=="Radiative" else prepare.N)}
    if set(active)!=expected:
        raise ValueError("inputs")
    for name in expected:
        if record(root/"data"/name)!=active[name]:
            raise ValueError(name)
    for t in prepare.TASKS:
        manifest=root/"manifests"/(t+".json")
        record(manifest)
        used={u+"."+k+".npz" for u in prepare.TRAINING[t] for k in ("train","val","cal")}
        used.add(t+".test.npz")
        if json.loads(manifest.read_bytes())!={k:active[k] for k in used}:
            raise ValueError("input manifest changed")
        c=root/"cache"/(t+".npz")
        q=root/"query"/(t+".npz")
        record(c)
        digest=record(q)
        batch=prepare.read(q)
        h=prepare.load(root,t,"test")
        n=prepare.N["test"]
        count=int(batch["cal_n"])
        if not np.array_equal(batch["group"],h["group"]) or not np.array_equal(batch["block"],h["block"]):
            raise ValueError("ids")
        for j,action in enumerate(menu.POLICIES):
            a=slice(j*(n+count)+count,(j+1)*(n+count))
            ids=batch["ids"][a]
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
            if len(z)!=50 or any(a.shape!=(8,n,16) or not np.isfinite(a).all() for a in z.values()):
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
                    for a in infer.VERSIONS:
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
