"""H266. Prior decision rules and corrected untrimmed analytic controls.

No test targets. Restore all seed and clock variants. Keep the old
uncorrected numerical branches only for a sensitivity analysis.
"""
import sys,time,torch,numpy as np
from pathlib import Path
from . import predict242 as p,bank247 as common,bank248 as delay,bank252 as fix
from . import bank258 as proxy,bank260 as wave,features261 as feat
from . import budget264 as train,control241 as legacy
from .registry import ar,save,table,SLOTS
from .report69 import archive
d=p.d
check=p.p.z.checked
load=p.p.z.load
STAGE="compare266a"
CLOCKS=train.CLOCKS
LOCK={p.STAGE:"61496f0f9f1037f59adc1c252cda925d428fa226223b45664428c8909a0388e1",
    common.STAGE:"712bd14c6ffddb5435046bfc066a6d795bee77722832b47fcb15ef0be4bc2905",
    delay.STAGE:"0762ab6342102e2ee89d7cf21f87584ea0a00f431043c7e0782c2120d2a6a693",
    fix.STAGE:"bc265758385464e0699dc1c10382dc1b3c09717fa6f752338ce2d19bcd8baf58",
    proxy.STAGE:"de4486d0fcc6cd5e98d7e15ecf9494d7c53d409d27c65983e1d300f7cdd6523e",
    wave.STAGE:"418c42ec6de2dce9f49c8c9b548ee3eedac7a5f8aff55c70547a3af524ebac03",
    feat.STAGE:train.LOCK,p.p.fit.STAGE:p.p.TRAIN,
    legacy.STAGE:"aa4aaddec8c9a9f4492d19b8d98db52c4acfc2aa40f6b2bd711504e3804fa201"}


def timed():
    torch.cuda.synchronize()
    return time.perf_counter()


def wait(home,i,previous):
    for _ in range(3000):
        log=home/previous/f"log{i}.log"
        lines=log.read_text().splitlines()if log.is_file()else []
        if lines and lines[-1].startswith("end "):return
        if any("Traceback"in t for t in lines):raise RuntimeError(f"failure in {previous} {i}")
        time.sleep(2.)
    raise TimeoutError(previous)


def scatter(a,cols=1):
    size=sum(map(len,a))
    out=a[0].new_empty((size//cols,cols,*a[0].shape[1:]))
    for j,b in enumerate(a):
        out[j::8]=b.unflatten(0,(-1,cols))
    return out.flatten(0,1)


def features(home,k,doc):
    parts=[feat.read(home,k,i,doc)for i in SLOTS]
    return {v:scatter([p[v]for p in parts],2)for v in parts[0]}


def collect(home,k,doc,m):
    cells=[m.read(home,k,j,doc)for j in SLOTS]
    return {name:{field:scatter([v[name][field]for v in cells])for field in cells[0][name]}
                   for name in m.BRANCHES}


def file(root,k):return root/f"{k}.npz"


def loadraw(home,k,docs):
    # Do not use the numerically unstable branches for dependent estimates.
    x=p.join(home,docs[p.STAGE],k)
    old={key:x[key]for key in fix.BRANCHES}
    assembled={}
    for m in (common,delay,proxy,wave,fix):
        assembled.update(collect(home,k,docs[m.STAGE],m))
    # The two kernel computations use independently distributed files.
    delta=(x["kernel"]["pred"]-assembled["kernel"]["pred"]).abs().max()
    x.update({key:assembled[key]for key in fix.BRANCHES})
    fields=[]
    names=[]
    errors={}
    def append(key,lab,values):
        u,v=values["pred"],values["valid"]
        assert u.shape==(d.data.counts(k),2,len(lab),16)
        assert v.all(),(k,key,int((~v).sum()))
        assert u.isfinite().all()
        errors[key]=int((~v).sum())
        fields.append(u.double())
        names.extend(key+"_"+s for s in lab)
    for key,lab in zip(p.BRANCHES,p.LABELS):append(key,lab,x[key])
    assert names==docs[p.STAGE]["names"]
    for m in (common,delay,proxy,wave):
        for key,lab in zip(m.BRANCHES,m.NAMES):
            if key not in p.BRANCHES:append(key,lab,assembled[key])
    used=len(names)
    for key,lab in zip(fix.BRANCHES,fix.NAMES):append("sensitivity_"+key,lab,old[key])
    assert len(names)==len(set(names))
    return x,assembled,torch.cat(fields,2),names,used,float(delta)


@torch.no_grad()
def run(root,home,i):
    wait(home,i,"direct265a")
    torch.backends.cuda.matmul.allow_tf32=False
    d.b.timecheck()
    docs={name:load(home/name,lock)for name,lock in LOCK.items()}
    fit=p.p.fit
    nets={(clk,j):fit.restore(home/fit.STAGE,j,clk,docs[fit.STAGE])for clk in CLOCKS for j in SLOTS}
    # Balance the last, larger panel. One GPU handles an entire panel.
    for k in d.PARTS[i::8]:
        fn=file(root,k)
        tag=fn.with_suffix(".json")
        if tag.exists():
            assert ar.stamp(fn)==ar.get(tag)["sha"]
            continue
        h,q=d.get(home,k,14)
        x,rebuilt,raw,names,used,drift=loadraw(home,k,docs)
        a=features(home,k,docs[feat.STAGE])
        # Independent check of both requests and interleaved histories.
        idx=torch.arange(12,device="cuda")
        sample={key:{key2:v[idx]for key2,v in item.items()}for key,item in rebuilt.items()}
        ref=feat.extract(h[idx],q[idx],sample)
        worst=0.
        for field,w in ref.items():
            x0=a[field][:len(w)]
            gap=(w.double()-x0.double()).abs()/(1.+w.double().abs())
            worst=max(worst,float(gap.max()))
        assert worst<2.e-5,(k,worst)
        t0=timed()
        inputs,extra=p.b.build(q,x)
        t1=timed()
        out=[]
        for clk in CLOCKS:
            pred=[]
            for j in SLOTS:
                y,labels,_,_=p.p.rule.infer(inputs,extra,nets[clk,j])
                pred.append(y.unflatten(0,(-1,2)))
            out.append(torch.stack(pred))
        out=torch.stack(out)
        t2=timed()
        assert out.shape==(2,8,len(h),2,len(labels),16)and out.isfinite().all()
        sha=save(fn,raw=raw.cpu().numpy(),policy=out.cpu().numpy())
        metrics=dict(panel=k,count=len(h),slot=i,features=t1-t0,decisions=t2-t1,kernel_diff=drift,
                     layout_diff=worst)
        ar.put(tag,dict(sha=sha,names=names,eligible=used,rules=labels,locks=LOCK,metrics=metrics))
        print("done",i,k,used,len(names),len(labels),drift,worst,flush=True)
    print("end",i,flush=True)


def seal(root,home):
    entries={}
    rows=[]
    cols=None
    for j,k in enumerate(d.PARTS):
        f=file(root,k)
        tag=f.with_suffix(".json")
        m=ar.get(tag)
        row=m["metrics"]
        assert (row["panel"],row["slot"],row["count"])==(k,j%8,d.data.counts(k))
        assert m["locks"]==LOCK and m["sha"]==ar.stamp(f)
        names={v:m[v]for v in ("names","eligible","rules")}
        if cols is None:cols=names
        assert names==cols
        rows.append(row)
        entries[f.name]=dict(sha=m["sha"],metadata=ar.stamp(tag))
    table(root/"timing.csv",rows)
    ar.put(root/"sealed.json",dict(locks=LOCK,files=entries,clocks=CLOCKS,
             timing=ar.stamp(root/"timing.csv"),**cols))
    print("cols",cols["eligible"],len(cols["names"]),len(cols["rules"]))
    print("locked",ar.stamp(root/"sealed.json"))
    archive(home,root,["sealed.json","timing.csv"],"pack266_")


if __name__=="__main__":
    folder,home,i=sys.argv[1:]
    assert folder==STAGE
    if i=="summary":seal(Path(folder),Path(home))
    else:run(Path(folder),Path(home),int(i))
