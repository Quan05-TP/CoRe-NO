"""Read the held-out labels only after the supplied prediction seal validates."""
from pathlib import Path
import csv
import json
import sys
import numpy as np
from . import inputs,calibrate,stats,seal
from .inputs import TASKS,LAYOUTS,sha
from .calibrate import CENTER

ENDPOINTS=("change_center","change","field_center","field")
MATCHED=("FNO48","ConvGRU48")
POOL=seal.ANALYTIC+MATCHED
ABLATED=("static48","single48","blind48","direct48")


def read(p):
    with np.load(p,allow_pickle=False) as z:
        return {k:z[k] for k in z.files}


def table(path,rows):
    with path.open("w",encoding="utf8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def stack(items):
    return {a:np.stack([row[a] for row in items]) for a in items[0]}


def rms(x):
    return np.sqrt(np.mean(x.reshape(8,64,-1)**2,-1))


def evaluate(p,y):
    err=p-y
    d=err[:,:,1]-err[:,:,0]
    return dict(change_center=rms(d[:,:,CENTER]), change=rms(d),
                field_center=rms(err[:,:,:,CENTER]),field=rms(err))


def energy(p,y):
    d=(y[:,1]-y[:,0])[:,CENTER]
    v=(p[:,:,1]-p[:,:,0])[:,:,CENTER]
    v2=np.mean(v*v)
    d2=np.mean(d*d)
    return dict(skill_pct=100*(1-np.mean((d-v)**2)/d2),
                rms_ratio=np.sqrt(v2/d2),cosine=np.mean(v*d)/max(1e-30,np.sqrt(v2*d2)))


def intervals(p,y,width,ids):
    e=abs((p[:,:,1]-p[:,:,0])-(y[:,1]-y[:,0]))[:,:,ids]
    rad=width[:,:,ids]
    if not (np.isfinite(rad).all() and (rad>=0).all()):
        raise ValueError("invalid uncertainty")
    score=2*rad+20*np.maximum(e-rad,0.)
    rmse=rms(e)
    order=rad.mean(2).argsort(axis=1,kind="stable")
    row=dict(joint_pct=100*np.mean((e<=rad).all(2)),
             marginal_pct=100*np.mean(e<=rad),mean_width=2*rad.mean(),
             interval_score=score.mean(),rmse=rmse.mean())
    for count in (16,32,48):
        row["rmse_keep"+str(count)]=np.take_along_axis(rmse,order[:,:count],axis=1).mean()
    return row


def panel(root,t,y):
    summary,coverage,case,diagnostics=[],[],[],[]
    measures={}
    for where in LAYOUTS:
        paths=[f"{t}.{where}.{s}.npz" for s in range(8)]
        pred=stack([read(root/"pred"/p) for p in paths])
        risk=stack([read(root/"risk"/p) for p in paths])
        trace=read(root/"trace"/f"{t}.{where}.npz")
        radius=calibrate.radii(trace["ratios"],trace["scale"])
        cpu=read(root/"analytic"/f"{t}.{where}.npz")
        pred.update({a:np.broadcast_to(v,(8,64,2,100)) for a,v in cpu.items()})
        measures[where]={}
        for name,p in pred.items():
            err=evaluate(p,y)
            measures[where][name]=err
            row={k:v.mean() for k,v in err.items()}
            summary.append(dict(task=t,layout=where,name=name,**row,**energy(p,y)))
            if name in ("full48","full48Updated","Trace","Hold","SpectralProbe","FNO48","ConvGRU48"):
                by_object={k:v.mean(0) for k,v in err.items()}
                case.extend(dict(task=t,layout=where,name=name,idx=i,**{k:v[i] for k,v in by_object.items()})
                            for i in range(64))
        for name in ("modal","constant","trace"):
            for scope,ids in (("center",CENTER),("field",np.arange(100))):
                p=pred["Trace" if name=="trace" else "full48"]
                r=(np.broadcast_to(radius[scope],(8,64,100)) if name=="trace"
                   else risk[name+"_"+scope])
                coverage.append(dict(task=t,layout=where,scale=name,scope=scope,
                                     **intervals(p,y,r,ids)))
        for i in range(8):
            r=pred["SpectralProbe"][i]
            u=pred["full48Updated"][i]
            residual=((y[:,1]-y[:,0])-(r[:,1]-r[:,0]))[:,CENTER]
            update=((u[:,1]-u[:,0])-(r[:,1]-r[:,0]))[:,CENTER]
            norm=np.mean((y[:,1,CENTER]-y[:,0,CENTER])**2)
            align=2*np.mean(residual*update)/norm
            cost=np.mean(update**2)/norm
            diagnostics.append(dict(task=t,layout=where,seed=i,
                selected=int(risk["used_update"][i]),alignment=align,cost=cost,net=align-cost,
                **{k:risk[k][i].mean() for k in risk if k.startswith("trained_")}))
    return measures,summary,coverage,case,diagnostics


def controls(measures,where,primary,kind,metric):
    group=measures[where]
    if kind=="strong":
        options=POOL
    elif kind=="matched":
        options=MATCHED
    elif kind=="ablation":
        options=ABLATED
    elif kind=="layouts":
        return {k:v[primary][metric] for k,v in measures.items() if k!=where}
    elif kind=="historical":
        options=POOL+("Mixer","DelayRoute","H9Flow48","H9RefFNO48","H9RefConvGRU48")
    elif kind=="full_pool":
        options=[k for k in group if k!=primary and "Updated" not in k and k!="Reversed"]
    elif kind=="H9layout":
        return {"H9":measures["H9"][primary][metric]}
    else:
        options=(kind,)
    return {k:group[k][metric] for k in options}


def make_contrasts(data,blocks,draws=10000):
    rows=[]
    macro=[]
    def compare(where,name,kind,metric,include=False):
        inputs_by_panel={}
        for t in TASKS:
            a=data[t][where][name][metric]
            ctrls=controls(data[t],where,name,kind,metric)
            inputs_by_panel[t]=(a,ctrls,blocks[t])
            rows.append(dict(task=t,layout=where,arm=name,comparison=kind,metric=metric,
                             **stats.contrast(a,ctrls,blocks[t],draws=draws)))
        if include:
            for weights,values in stats.macro(inputs_by_panel,draws=draws).items():
                macro.append(dict(weights=weights,layout=where,arm=name,comparison=kind,
                                  metric=metric,**values))
    for metric in ENDPOINTS:
        for where in ("Target","H9"):
            for kind in ("strong","matched","ablation","Trace","Hold","SpectralProbe","Reversed","full_pool"):
                compare(where,"full48",kind,metric,True)
        for kind in ("layouts","H9layout"):
            for name in ("full48","FNO48","ConvGRU48","Trace","SpectralProbe"):
                compare("Target",name,kind,metric,True)
        compare("H9","full48","historical",metric,True)
    for where in ("Target","H9"):
        for arm in ABLATED:
            compare(where,"full48",arm,"change_center")
        names=["full","ConvGRU","FNO"]
        if where=="H9":
            names+=["H9Flow","H9RefFNO","H9RefConvGRU"]
        for arm in names:
            for extra in (["","Updated"] if arm=="full" or arm.startswith("H9") else [""]):
                for cap in (48,192):
                    compare(where,arm+str(cap)+extra,arm+"12"+extra,"change_center")
            if where=="Target":
                compare(where,arm+"48",arm+"48Half","change_center")
        for name in ["full12","full48","full192"]:
            compare(where,name+"Updated","SpectralProbe","change_center")
    return rows,macro


def score(root,output,pin):
    seal.check(root,pin)
    index=json.loads(seal.INDEX.read_bytes())
    manifest=root/"labels"/"manifest.json"
    if sha(manifest)!=index["manifests"]["labels"]:
        raise ValueError("incorrect scoring file")
    m=json.loads(manifest.read_bytes())
    errors,coverage,individual,diagnostics=[],[],[],[]
    data,blocks={},{}
    for task in TASKS:
        p=root/"labels"/(task+".test.npz")
        if sha(p)!=m[p.name]["sha256"]:
            raise ValueError("labels changed")
        a=read(p)
        names=index["selection"][task]["group"]
        if a["group"].tolist()!=names or a["y"].shape!=(64,2,100):
            raise ValueError("changed label order")
        blocks[task]=index["selection"][task]["block"]
        data[task],e,c,i,d=panel(root,task,a["y"].astype("f8"))
        errors.extend(e)
        coverage.extend(c)
        diagnostics.extend(d)
        individual.extend(dict(group=names[v["idx"]],**v) for v in i)
    contrasts,macro=make_contrasts(data,blocks)
    results=dict(errors=errors,coverage=coverage,trajectories=individual,
                 diagnostics=diagnostics,contrasts=contrasts,macro=macro)
    output.mkdir(parents=True,exist_ok=False)
    files={}
    for name,rows in results.items():
        p=output/(name+".csv")
        table(p,rows)
        files[p.name]=sha(p)
    for filename in ("compute.csv","seal.json"):
        p=output/filename
        p.write_bytes((root/filename).read_bytes())
        files[p.name]=sha(p)
    audit=dict(pin=pin,files=files,labels=sha(manifest),rows={k:len(v) for k,v in results.items()},
               scoring=sha(__file__),statistics=sha(stats.__file__))
    (output/"audit.json").write_text(json.dumps(audit,indent=2,sort_keys=True))
    print(json.dumps(audit),flush=True)


if __name__=="__main__":
    score(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
