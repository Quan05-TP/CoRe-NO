"""Offline design, not a cluster launcher. All durations are scenario assumptions.
--pilot FILE takes CSV task,method,minutes for complete single fits incl validation.
"""
import argparse,csv,hashlib,json,math
from collections import Counter
from pathlib import Path
OUT=Path(__file__).resolve().parent/'plan'
SEEDS=(13,29,47)
# method, cost multiplier wrt scenario time
MODEL={
"P":("shared plus private response operator",1.15),
"S":("same response backbone, shared block only",.92),
"I":("same backbone, no explicit source conditioning at inference",.9),
"DK":("capacity matched conditional deep kernel with footprint integration",1.12),
"MIMO":("MIMONet",.8),"G":("geometry-informed graph neural operator (GINO)",1.12),
"F":("FNO with masked loss where needed",.8),"C":("CNO with masked loss where needed",1.),
"T":("Transolver",1.35),"D":("DeepONet",.7),"NP":("Neural Operator Process",1.15),
"LANO":("latent autoregressive partial-observation adaptation",1.45),
"B":("basis-to-basis operator",.85),"GF":("geometry and physics encoded FNO adaptation",1.25),
"SE":("Senseiver",1.15),"V":("Voronoi CNN",.65),"ICON":("in-context operator network",1.3),
"CF":("conditional generative flow matching",2.0),"PG":("process-guided temperature LSTM",.85),
"CORE":("CoRe-NO SH-Transolver",1.05),"XGB":("boosted trees, CPU cost outside GPU total",0.),
}
# id, stage, evidence, train labels, target inputs, methods, reference minutes (low/mid/slow)
CASES=[
("LDC",1,"strict","42 fixed nodes per source","lid drive history only",
 "P S I DK MIMO D G F C T NP B",(6,14,36)),
("HX",1,"strict","40 fixed nodes per source","wall heat flux and inlet",
 "P S I DK MIMO D G F C T NP B",(6,14,36)),
("AR",1,"strict","256 interior nodes per source","geometry, inflow and 16 wall pressure taps, Re split",
 "P S I DK T G GF MIMO F NP B LANO",(17,42,110)),
("CH",1,"strict","64 fixed fluid labels per source","solid temperatures plus commanded heating",
 "P S I DK F C MIMO NP B CF",(10,24,65)),
("OP",1,"partial","dense source, Poisson rough","PDE-OBS V2 U256 -> unseen masks",
 "P F C SE V",(15,52,210)),
("RP",1,"forward","dense source","RPB Poisson official input",
 "P D F C G T",(9,22,62)),
("AA",2,"strict","256 interior nodes per source","inflow and 16 wall pressure taps, AoA split",
 "P S I DK T G GF MIMO NP B",(17,42,110)),
("AG",2,"strict","256 interior nodes per source","inflow and 16 wall pressure taps, geometry families",
 "P S I DK T G GF MIMO NP B",(17,42,110)),
("LK",2,"strict","3 internal depths per source profile","historical weather and external morphology",
 "P S I DK MIMO NP CORE PG B XGB",(5,12,35)),
("LDN",2,"native","original source","original MIMONet LDC task",
 "P MIMO G D",(8,18,42)),
("HXN",2,"native","original source","original MIMONet heat exchanger task",
 "P MIMO G D",(8,18,42)),
("AF",2,"native","original source","AirfRANS Full inflow and geometry; no pressure taps",
 "P T G GF",(24,60,160)),
("OD",2,"partial","dense source, Darcy medium","PDE-OBS V2 U256 -> unseen masks",
 "P F C SE V",(15,52,210)),
("ON",2,"partial","dense source, NS rough","PDE-OBS V2 U256 initial state -> frames 1-3",
 "P F C SE V",(20,70,240)),
("RW",2,"forward","dense source","RPB Wave official input",
 "P D F C G T",(9,22,62)),
("RN",2,"forward","dense source","RPB Navier-Stokes official input",
 "P D F C G T",(12,33,90)),
("XC",2,"transfer","RPB Poisson, Wave, NS tasks","held-out Darcy with support pairs; frozen weights",
 "P S B ICON NP",(26,64,180)),
("LR",2,"layout","42 rotating source labels with fixed central exclusion","same LDC test queries",
 "P S MIMO DK NP",(6,14,36)),
("LC",2,"layout","168 fixed source labels","same LDC test queries",
 "P S MIMO DK NP",(6,14,36)),
("AR0",2,"layout","256 interior nodes per source","AirfRANS Re split, retrain with inflow and no taps",
 "P S T GF DK",(17,42,110)),
]
PILOT={("LDC","P"),("LDC","MIMO"),("HX","P"),("HX","DK"),("AR","P"),("AR","T"),
       ("CH","P"),("CH","CF"),("OP","P"),("OP","C"),("RP","P"),("RP","F")}

def design():
    rows=[]
    for task,stage,track,train,target,models,mins in CASES:
        for model in models.split():
            title,cost=MODEL[model]
            for seed in SEEDS:
                rows.append(dict(run=f"{task}-{model}-{seed}",task=task,stage=stage,track=track,
                   method=model,description=title,seed=seed,source_supervision=train,target_inputs=target,
                   target_interior="forbidden_all_times" if track=="strict" or track=="layout" else "task_specific",
                   train_access="permitted_train_and_validation_views_only",test_gate="after_global_freeze",
                   order="dev" if (task,model) in PILOT and seed==SEEDS[0] else "regular",
                   device="gpu" if cost else "cpu",**{k:round(cost*t,2) for k,t in zip(("fast_min","mid_min","slow_min"),mins)}))
    assert len({r['run'] for r in rows})==len(rows)
    assert sum(r['order']=='dev' for r in rows)==len(PILOT)
    return sorted(rows,key=lambda r:(r["stage"],r['order']!="dev",-r["mid_min"],r["run"]))

def budget(rows,measure=None,eff=.73):
    measure=measure or {}
    report={"status":"partial_pilot_estimate" if measure else "design_only_no_jobs_submitted",
        "base_minutes":"assumptions for train + validation per fit, not measured throughput",
        "pilot_overrides_minutes":{a+"-"+b:t for (a,b),t in measure.items()},
        "eta_excludes":["engineering","network and queue","public data download and conversion before submission",
            "non-automatic model revisions","paper writing","external extensions"],
        "parallel_cards":4,"effective_efficiency":eff,"development_rows_included":len(PILOT),
        "stages":{}}
    for group,rr in [("stage1",[r for r in rows if r['stage']==1]),("full",rows)]:
        stats=report["stages"][group]={"fits":len(rr),"device":dict(Counter(r["device"] for r in rr)),
             "tracks":dict(Counter(r['track'] for r in rr)),"scenarios":{}}
        for i,label in enumerate(("fast","mid","slow")):
            rates=[measure.get((r["task"],r["method"]),r[label+"_min"])/60 for r in rr]
            # Two short trials per recipe with a fixed cap of 1/8 of one fit each,
            # repeated for instability where necessary. Total allowed GPU reserve below.
            dev=[.15,.25,.35][i]*sum(rates)
            tail=([4,8,16] if group=="stage1" else [10,18,36])[i]
            generation=[2,6,18][i]
            fit=sum(rates)/(4*eff)
            hours=(sum(rates)+dev)/(4*eff)+tail+generation
            stats["scenarios"][label]=dict(card_hours=round(sum(rates),2),development_reserve_card_h=round(dev,2),
              fit_wall_h=round(fit,2),cpu_inference_audit_wall_h=tail,simulation_wall_h=generation,total_wall_h=round(hours,2),
              pilot_fit_wall_h=round(sum(t for r,t in zip(rr,rates) if r["order"]=="dev")/(4*eff),2),
              mean_gpu_fit_minutes=round(60*sum(rates)/stats["device"]["gpu"],2),
              mean_gpu_fit_cap_for_72h_min=round(60*(72-tail-generation)*4*eff/(1+[.15,.25,.35][i])/stats["device"]["gpu"],2))
    return report

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write",action="store_true")
    p.add_argument("--pilot",type=Path)
    p.add_argument("--efficiency",type=float,default=.73)
    a=p.parse_args()
    if not .1<=a.efficiency<=1: p.error('efficiency out of range')
    rows=design()
    measured={}
    if a.pilot:
        keys={(r["task"],r["method"]) for r in rows if r["device"]=="gpu"}
        with a.pilot.open(encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                k=r["task"],r["method"]
                t=float(r["minutes"])
                if k not in keys or k in measured or not (math.isfinite(t) and t>0): p.error('invalid override')
                measured[k]=t
    report=budget(rows,measured,a.efficiency)
    if a.write:
        if a.pilot or a.efficiency!=.73:p.error("redirect updated budgets to a new file")
        csv_path=OUT/"general-runs.csv"
        with csv_path.open("w",newline="",encoding="utf-8-sig") as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        report["matrix_sha256"]=hashlib.sha256(csv_path.read_bytes()).hexdigest()
        (OUT/"general-budget.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf8")
    print(json.dumps(report,indent=2))

if __name__=="__main__":main()
