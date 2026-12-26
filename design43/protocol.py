"""Predeclared programs, slots and evaluation rules. No field data."""
BEFORE="a2e9726c62928a7838958392b70ad757e7cc3fafd7e786d29e27a09706434580"
SEEDS=(4311461,4311479,4311497,4311511,4311547,4311581,4311587,4311599)
CLOCKS=("fixed","time")
BUDGET=dict(fixed=32768,batch=128,limit=270.,quantum=256,maximum=196608,lr=.00054)
SOURCES=253440
RECORDS=45660
WIDTH=83
ORDINARY=("March","Chart","Conv","Fourier","DeepONet","Attention","SymWide",
          "Regress","TravelBig","OrderDense","OrderHybrid","Cone","Window","Branch")
SPATIAL=("Repeat","Diagonal","Bridge","Position","DenseTime","DenseEdge","DenseMix","DenseSpace")
ALTERNATE=("Choice","DensePolicy","Balanced","Junction")
CANDIDATES=("Paths","Coupling","Focused")
ABLATE=("NoPhaseJet","NoLong","NoJet","Backward","NoContinuation","NoClosure","NoDirection")
SPECIALIST=("OnTime","OnEdge","OnMix","OnSpace","PathsTime")
MODELS=CANDIDATES+ORDINARY+SPATIAL+ALTERNATE+ABLATE+SPECIALIST
assert len(MODELS)==len(set(MODELS))
FEATURED=CANDIDATES+ALTERNATE
JOINT=FEATURED+ABLATE
ARMS=("0","1","2","3")
FORCED={"Repeat":0,"Diagonal":1,"Bridge":2,"Position":3,"DenseTime":0,
        "DenseEdge":1,"DenseMix":2,"DenseSpace":3,
        "OnTime":0,"OnEdge":1,"OnMix":2,"OnSpace":3,"PathsTime":0}
STATIC=("Hold","Trace","TraceJ0","Ridge","Nystrom","FullAKR","CenterAKR")
REGULAR=("Learned","Static","Open","Cap","Slope","Uniform")+ARMS
PRIMARY="Coupling"
NOMINEE=PRIMARY+".Learned"
PANELS=("Cylinder","Control","FSI","Foil","Air","RIHAC","Heated",
        "Roll8","Roll14","Roll13","Pulse2","Pulse6","Pulse14")
SIZES=(12960,1620,5400,5220,7680,5184,4140,576,576,576,576,576,576)
GROUPS=(72,1,5,6,1,9,23,32,32,32,576,576,576)
assert sum(SIZES)==RECORDS
SHUFFLE=43979501
DRAWS=10000
BSS=4396032


def roster(slot):
    assert 0<=slot<8
    k=(slot*17)%len(MODELS)
    return MODELS[k:]+MODELS[:k]


def columns(name):
    if name in FEATURED:return REGULAR
    if name in ABLATE:return ("Learned",)
    assert name in MODELS
    return ("Only",)


TRAINED=tuple(k+"."+p for k in MODELS for p in columns(k))
METHODS=TRAINED+STATIC
assert len(METHODS)==len(set(METHODS))and NOMINEE in METHODS
COMMON=tuple(n for n in TRAINED if n.split(".")[0]in ORDINARY+SPATIAL+ALTERNATE)
TARGETS=("trace","stack","fixed","adaptive","practical","same","single","ablation","study")
POOLS={
 "trace":("Trace",),"stack":("FullAKR","CenterAKR"),
 "fixed":tuple(k+".Only"for k in ORDINARY+SPATIAL)+STATIC,
 "adaptive":tuple(n for n in COMMON if n.split(".")[0]in ALTERNATE),
 "practical":COMMON+STATIC,
 "single":tuple(PRIMARY+"."+k for k in ARMS),
 "ablation":tuple(k+".Learned"for k in ABLATE),
 "study":tuple(n for n in METHODS if n!=NOMINEE)}
REPLAY=("DensePolicy","Choice","Balanced","Junction","Paths","Focused")
PANEL_GROUPS={"Flow":PANELS[:4],"Public":PANELS[:7],"Convection":PANELS[7:10],
              "Echo":PANELS[10:],"Transport":("RIHAC","Heated"),
              "Replicated":("Cylinder","FSI","Foil","RIHAC","Heated")}
# Weight all panels equally inside a prespecified group. Flow and
# acoustic replication are intentionally not described as independent PDEs.


def manifest():
    return dict(before=BEFORE,seeds=SEEDS,clocks=CLOCKS,budget=BUDGET,sources=SOURCES,
                records=RECORDS,width=WIDTH,models=MODELS,arms=ARMS,static=STATIC,
                forced=FORCED,columns={k:columns(k)for k in MODELS},nominee=NOMINEE,
                panels=PANELS,sizes=SIZES,groups=GROUPS,shuffle=SHUFFLE,draws=DRAWS,
                bss=BSS,pools=POOLS,replay=REPLAY,mixes=PANEL_GROUPS)
