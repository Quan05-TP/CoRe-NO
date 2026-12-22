"""Source transfer diagnosis only. No test cohorts or model changes."""
from pathlib import Path
import json,time,sys
import numpy as np, torch
from observatory.h15 import predict,formal,panels,fit,modalcheck,protocol as P,mechanism
from observatory.h15.ranges import read,write
from observatory.h15.source import norm,rms

def run(root,old):
    torch.set_num_threads(1)
    files=old/"weights"/"main"
    layout="Thermal1Now"
    d=read(root/"development"/("thermal_"+layout+".npz"))
    held={k:panels.public(old,layout,k,"cpu")for k in ("oldDev","oldRB","oldAcoustic")}
    held["DriveDev"]=(torch.as_tensor(d["x"]),torch.as_tensor(d["y"]))
    folder=root/"diagnostic"
    rows={}
    with torch.no_grad():
        for k,(slot,mode,name,view,cap,arm,seed)in formal.listjobs("main").items():
            if name!=layout or slot%2==0 or arm not in (*P.REPLAY,"Retarded.NoOdd","Dispatch.Uniform","Synthesis.Empty"):
                continue
            rec=files/(k+".json")
            if not rec.exists():continue
            cfg=json.loads(rec.read_bytes())
            ck=formal.checked(files/(k+".pt"),cfg["sha"])
            net=predict.rebuild(name,arm,ck,device="cpu")
            cal=modalcheck.Certificate()
            cal.load_state_dict(ck["cal"])
            cal.eval()
            r={}
            for part,(x,y)in held.items():
                p,a,f,s=modalcheck.features(net,x)
                u=modalcheck.infer(cal,f,a)
                a=mechanism.signed_metrics((p*s).numpy()[None],y.numpy())
                b=mechanism.classify((p*s).numpy()[None],u["prob"].numpy()[None],y.numpy())
                q=mechanism.signed_metrics((u["corrected"]*s).numpy()[None],y.numpy())
                r[part]=dict(signal=a,cert=b,corrected=q)
            rows[k]=dict(arm=arm,seed=seed,metrics=r)
    write(folder/"thermal.json",rows)
    print("development",len(rows),flush=True)
    for arm in sorted({v["arm"]for v in rows.values()}):
        sub=[v["metrics"]for v in rows.values()if v["arm"]==arm]
        print(arm,len(sub),np.mean([[v["DriveDev"]["signal"][m]for m in
            ("gain","alignment","amplitude","mean_rel","large_rel","middle_rel","fine_rel")]+
            [v["DriveDev"]["corrected"]["gain"],v["DriveDev"]["cert"]["decision"]["vs_hold"],
              v["oldDev"]["signal"]["gain"]]for v in sub],0).round(3),flush=True)
if __name__=="__main__":run(*map(Path,sys.argv[1:3]))
