"""Readable companion to the unchanged H44 paired test. No model selection."""
import csv
import io
from pathlib import Path
import numpy as np
from . import protocol as A,records as R


def num(x,places=2):
    x=float(x)
    return f"{x:.{places}f}" if np.isfinite(x) else "n/a"


def avg(rows,key):
    return float(np.mean([float(a[key]) for a in rows]))


def evidence(row):
    return (f"{num(row['gain'])} [{num(row['lo'])}, {num(row['hi'])}] "
            f"{int(row['positive'])}/8")


def index(rows,keys):
    keys=keys.split()
    d={tuple(r[k] for k in keys):r for r in rows}
    assert len(d)==len(rows)
    return d


def make(rows,status):
    text=[]
    put=text.append
    def row(*cells):
        put("|"+"|".join(str(v).replace("|"," / ") for v in cells)+"|")
    def head(*cells):
        put("")
        row(*cells)
        row("---",*["---:"]*(len(cells)-1))
    def title(msg,desc):
        put("")
        put("## "+msg)
        put("")
        put(desc)
    env=index(rows["envelopes"],"clock panel pool rule")
    comparisons=index(rows["paired"],"clock panel method")
    decision=index(rows["decision"],"panel pool")
    sense=index(rows["sensing"],"clock panel model seed")
    risk=index(rows["calibration"],"clock panel model seed")
    retain=index(rows["retained"],"clock panel model seed keep")
    put("# H44 paired comparison")
    put("")
    put("[Protocol](DECISION.md) / [Checks](TEST.md) / [Receipt](return.json) / [Data](report)")
    put("")
    put(f"One prespecified predictor, **{A.NOMINEE}**, at 75 measurements. "
        "Each risk is the mean spatial RMS error of the signed central change, divided by the "
        "corresponding zero-change error. Positive percentages of relative "
        "error reduction favor the nominee. Brackets give paired 95% pointwise intervals "
        "from 10,000 resamples. Counts give positive paired signs among eight training "
        "seeds. Reselection within a control pool occurs for every seed and resample.")
    public=A.PANELS+("Porous",)
    puts=[("per-system practical leaders","broad"),("practical and exact readout replay","decoderAndBroad"),
          ("porous convection against practical leaders","thermal"),
          ("porous convection and exact readout replay","thermalDecoder")]
    title("Registered checks",
          "A pass requires all eight gains and the lower confidence limit to be positive "
          "at both 32,768 updates and the 270 s training cap. For broad transfer, "
          "both systems, each porous plane and the two-system mean must pass. "
          "The two planes use the same 12 runs. Both use the same bootstrap weights. "
          "The four rooms give very limited evidence about variability across rooms.")
    for name,k in puts:
        put("")
        put(f"* {name.capitalize()} **{'pass' if status[k] else 'fail'}**")
    head("Control pool","Passes on Sound, Center, Boundary, Porous","Combined","All five")
    for k in ("practical","same","fixed","adaptive","study","trace","stack","hold","single","ablation"):
        wins=sum(int(decision[p,k]["stable"]) for p in public)
        m=int(decision["Combined",k]["stable"])
        assert (wins==len(public) and m==1)==status[k]
        row(k,str(wins)+"/4",m,"yes" if status[k] else "no")
    for c in A.CLOCKS:
        title(c.capitalize()+" comparison by panel",
              "Sound is measured. Center and Boundary are simulations at two different heights. "
              "Practical compares 177 choices with equal report budgets. Same compares the "
              "13 replays and six alternatives on the nominee's exact observation path.")
        head("Panel","Groups","Risk","Best practical","Gain %","Best same","Gain %")
        for p,n in zip(A.PANELS,A.GROUPS):
            u,v=[env[c,p,k,"panel"] for k in ("practical","same")]
            row(p,n,num(u["risk"],5),u["winner"],evidence(u),v["winner"],evidence(v))
        title(c.capitalize()+" pooled risks",
              "The per-panel rule takes the mean of different best comparator risks. "
              "Common uses the same comparator in every panel. Porous weights planes equally. "
              "Combined weights sound and porous equally. Study includes interventions.")
        head("Group","Pool","Risk","Per-panel gain %","Common gain %","Common selection")
        for p in A.PANEL_GROUPS:
            for k in ("practical","same","study","trace","stack","hold","single"):
                u,v=[env[c,p,k,r] for r in ("perPanel","common")]
                row(p,k,num(u["risk"],5),evidence(u),evidence(v),v["winner"])
        title(c.capitalize()+" direct contrasts",
              "Percent error reductions against each control. Single allows one fixed program "
              "out of four using the same weights. Coupling is the H43 nominee. "
              "Trace and the better of two adaptive kernel regressors (AKR) use fixed reports.")
        head("Panel","Hold","Trace","Best AKR","Best fixed program","Coupling","DensePolicy","NoLong")
        for p in A.PANELS+tuple(A.PANEL_GROUPS):
            rule="panel" if p in A.PANELS else "perPanel"
            row(p,*[num(env[c,p,k,rule]["gain"]) for k in ("hold","trace","stack","single")],
                *[num(comparisons[c,p,k+".Learned"]["gain"]) for k in ("Coupling","DensePolicy","NoLong")])
        title(c.capitalize()+" interventions",
              "Paired gain with pointwise intervals. NoAdjust removes the conditional "
              "design correction. Within removes the between-hypothesis covariance. Known "
              "treats dynamics as if revealed. Those changes can alter the acquired values. "
              "All later changes hold the entire observation path fixed. A component "
              "can contribute without the full predictor surpassing competing methods.")
        head("Intervention",*A.PANELS,"Porous","Combined")
        for k in A.VARIANTS:
            row(k,*[evidence(comparisons[c,p,A.PRIMARY+"."+k]) for p in A.PANELS+tuple(A.PANEL_GROUPS)])
        title(c.capitalize()+" whole rooms and runs",
              "The competitors in each row were selected by the overall panel risk. "
              "The last column reselects the best practical competitor on the remaining "
              "rooms or runs after omitting this row. None of these are extra test systems.")
        head("Panel","Unit","Windows","Risk","vs Hold %","vs practical %","vs same %","Omit gain %")
        omitted=index(rows["leave"],"clock panel omit pool")
        rooms=("Room B","VR Lab","Listening Room","Product Room")
        cases=[f"C{i}" for i in [*range(1,12),14]]
        units=index(rows["units"],"clock panel group")
        for p,n in zip(A.PANELS,A.GROUPS):
            names=rooms if p=="Sound" else cases
            d=[units[c,p,str(i)] for i in range(n)]
            total=sum(float(t["windows"]) for t in d)
            assert total==A.SIZES[A.PANELS.index(p)]
            e,h=[sum(float(t[k])*float(t["windows"]) for t in d) for k in ("error","hold")]
            np.testing.assert_allclose(e/h,float(env[c,p,"practical","panel"]["risk"]),rtol=1.e-8)
            for i,t in enumerate(d):
                risk0=float(t["error"])/float(t["hold"]) if float(t["hold"]) else np.nan
                row(p,names[i],t["windows"],num(risk0,5),num(t["skill"]),
                    num(t["practicalGain"]),num(t["sameGain"]),
                    num(omitted[c,p,str(i),"practical"]["gain"]))
            if p=="Sound":
                roomskills=np.array([float(t["skill"]) for t in d])
        put("")
        put("Equal room average skill vs zero change is "+num(np.mean(roomskills))+
            "%. The registered primary estimate pools absolute errors before division.")
        title(c.capitalize()+" measurement scales",
              "ISOBEL uses a causal filter (Hz), stored-sample stride and first or last 64 "
              "time origins. Porous rows use spatial width in cells and first snapshot number. "
              "Here the comparator is selected within each cell for description only. "
              "The primary panel comparisons above use no such selection.")
        head("Panel","Hz or width","Stride or start","Half","Windows","Risk","Practical","Gain %","Same gain %")
        slices=index(rows["strata"],"clock panel strideOrStart sizeOrBand half pool")
        for p in A.PANELS:
            items=sorted([t for t in rows["strata"] if t["clock"]==c and t["pool"]=="practical"
                    and t["panel"]==p],key=lambda t:tuple(int(t[k])for k in
                    ("sizeOrBand","strideOrStart","half")))
            assert sum(int(t["windows"]) for t in items)==A.SIZES[A.PANELS.index(p)]
            for t in items:
                a,b,h=t["strideOrStart"],t["sizeOrBand"],t["half"]
                when=("early","late")[int(h)] if p=="Sound" else "-"
                value=int(a) if p=="Sound" else int(a)+1
                row(p,b,value,when,t["windows"],num(t["risk"],5),t["winner"],
                    num(t["gain"]),num(slices[c,p,a,b,h,"same"]["gain"]))
        title(c.capitalize()+" information value",
              "First space is the fraction requesting four normal measurements first. "
              "Second space is the fraction buying lateral measurements at the second stage. "
              "Switch is the frequency of changing the second choice relative to Open, "
              "which cannot react to the four new values. Gains use the ratio of seed mean "
              "risks. The last two columns split the gap to the four-way hindsight minimum "
              "as percentages of the zero-change error. That minimum is unattainable.")
        head("Panel","First space %","Second space %","Switch %","Gain vs Open %","vs Static %",
             "vs Uniform %","First gap","Second gap")
        for p,n in zip(A.PANELS,A.SIZES):
            d=[sense[c,p,A.PRIMARY,str(s)] for s in A.SEEDS]
            assert all(int(t["windows"])==n for t in d)
            assert np.isclose(avg(d,"firstBound")+avg(d,"secondRegret"),avg(d,"regret"),atol=1.e-20)
            row(p,*[num(100*avg(d,k)/n) for k in ("chosenSpace","secondSwitch","openChange")],
                *[num(comparisons[c,p,A.PRIMARY+"."+k]["gain"]) for k in ("Open","Static","Uniform")],
                *[num(100*avg(d,k)/avg(d,"hold")) for k in ("firstBound","secondRegret")])
        title(c.capitalize()+" confidence and retained cases",
              "The event is a strict win against zero change. The Brier score, ten-bin "
              "absolute calibration gap and rank AUC are averaged across seeds. Any seed "
              "with constant labels gives an undefined panel AUC. Retained skill is the "
              "mean percent error reduction over zero change after keeping the most "
              "confident cases in each seed. It does not establish observability.")
        head("Panel","Actual %","Predicted %","Brier","Calibration gap","AUC",
             "Top 10%","Top 25%","Top 50%","All")
        for p in A.PANELS:
            d=[risk[c,p,A.PRIMARY,str(s)] for s in A.SEEDS]
            def chosen(rate):
                return [retain[c,p,A.PRIMARY,str(s),rate] for s in A.SEEDS]
            np.testing.assert_allclose(avg(d,"skill"),avg(chosen("1"),"skill"),atol=1.e-8)
            row(p,*[num(100*avg(d,k)) for k in ("winRate","prediction")],
                *[num(avg(d,k),4) for k in ("brier","ece","auc")],
                *[num(avg(chosen(k),"skill")) for k in ("0.1","0.25","0.5","1")])
    if "training" in rows:
        title("Measured costs",
              "Median over eight cards. Forecast seconds apply to all 12,288 windows on "
              "one card for the indicated rule at the time snapshot. They include the "
              "query ledger. Snapshots share the same fit. The fixed-step snapshot can "
              "exceed 270 seconds. Simulator and storage costs are outside the cap.")
        head("Method","Parameters","Fixed seconds","Timed steps","Timed seconds","Forecast seconds")
        for k in A.MODELS:
            label=k+"."+A.columns(k)[0]
            def med(t,key,clock,method):
                data=[float(q[key]) for q in rows[t] if q["clock"]==clock and
                      q["model" if t=="training" else "method"]==method]
                assert len(data)==8
                return float(np.median(data))
            row(label,int(med("training","parameters","fixed",k)),
                num(med("training","seconds","fixed",k)),
                int(med("training","steps","time",k)),num(med("training","seconds","time",k)),
                num(med("inference","seconds","time",label),3))
        put("")
        put("[All inference times](report/inference.csv) include the CPU "
            "comparisons and each adaptive program separately. "
            "[Training log](report/training.csv) lists every checkpoint.")
    put("")
    put("[Unit risks](report/units.csv) / [Omit one unit](report/leave.csv) / "
        "[Scale and stride](report/strata.csv) / [All direct comparisons](report/paired.csv) / "
        "[Confidence bins](report/bins.csv) / [Action frequencies](report/sensing.csv)")
    return "\n".join(text)+"\n"


def parse(table):
    return list(csv.DictReader(io.StringIO(table.decode())))


def run(base):
    manifest=R.read(base/"return.json")
    assert not manifest["header"].get("synthetic",False)
    rows={}
    for k,pin in manifest["pins"].items():
        raw=(base/"report"/(k+".csv")).read_bytes()
        assert R.sha(raw)==pin["digest"]
        rows[k]=parse(raw)
        assert len(rows[k])==pin["length"]
    card=make(rows,manifest["flags"])
    R.put(base/"TABLES.md",card.encode())
    return R.sha(card.encode())


if __name__=="__main__":
    print(run(Path(__file__).parent))
