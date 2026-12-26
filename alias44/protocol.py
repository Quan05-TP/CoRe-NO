"""Predeclared programs, slots and evaluation rules. No field data."""
BEFORE="0b8fc5a49755589c4b8cf53324749dc03b0f4e911fab34702dd548ef38f925cf"
SEEDS=(4311461,4311479,4311497,4311511,4311547,4311581,4311587,4311599)
CLOCKS=("fixed","time")
BUDGET=dict(fixed=32768,batch=128,limit=270.,quantum=256,maximum=196608,lr=.00054)
SOURCES=253440
RECORDS=12288
WIDTH=83
ORDINARY=("March","Chart","Conv","Fourier","DeepONet","Attention","SymWide",
          "Regress","TravelBig","OrderDense","OrderHybrid","Cone","Window","Branch")
SPATIAL=("Repeat","Diagonal","Bridge","Position","DenseTime","DenseEdge","DenseMix","DenseSpace")
ALTERNATE=("Choice","DensePolicy","Balanced","Junction")
CANDIDATES=("Paths","Coupling","Focused")
ABLATE=("NoPhaseJet","NoLong","NoJet","Backward","NoContinuation","NoClosure","NoDirection")
SPECIALIST=("OnTime","OnEdge","OnMix","OnSpace","PathsTime")
PREVIOUS=CANDIDATES+ORDINARY+SPATIAL+ALTERNATE+ABLATE+SPECIALIST
NEW=("Resolve","Witness","Benefit","Hybrid","Tested","Carry","AdaptiveRoot",)
PROBES=("Misalign","Empty","Blind",)
EXTRA=NEW+PROBES
MODELS=PREVIOUS+EXTRA
assert len(MODELS)==len(set(MODELS))
FEATURED=CANDIDATES+ALTERNATE+NEW
JOINT=FEATURED+ABLATE+PROBES
ARMS=("0","1","2","3")
FORCED={"Repeat":0,"Diagonal":1,"Bridge":2,"Position":3,"DenseTime":0,
        "DenseEdge":1,"DenseMix":2,"DenseSpace":3,
        "OnTime":0,"OnEdge":1,"OnMix":2,"OnSpace":3,"PathsTime":0}
STATIC=("Hold","Trace","TraceJ0","Ridge","Nystrom","FullAKR","CenterAKR")
REGULAR=("Learned","Static","Open","Cap","Slope","Uniform")+ARMS
PRIMARY="Resolve"
NOMINEE=PRIMARY+".Learned"
PANELS=("Sound","Center","Boundary")
SIZES=(6144,3072,3072)
GROUPS=(4,12,12)
assert sum(SIZES)==RECORDS
SHUFFLE=44985101
DRAWS=10000
BSS=44276151


def schedule(slot):
    assert 0<=slot<8
    k=slot*len(EXTRA)//8
    return EXTRA[k:]+EXTRA[:k]


def roster(slot):
    assert 0<=slot<8
    k=slot*len(MODELS)//8
    return MODELS[k:]+MODELS[:k]


VARIANTS=("NoAdjust","Within","Known","Raw","Likelihood","Censor","NoWave","NoFlow",
          "NegPhase","Free","OnlyWave","Spectrum","Sweeping","Mix","Calm","Allow",
          "Close","Resonant","Reverberant","BalancedMix","HighBand","Amplify")
DECODERS=("OnlyWave","Spectrum","Sweeping","Mix","Raw","Likelihood")
SAME_PLAN=tuple(k for k in VARIANTS if k not in ("NoAdjust","Within","Known"))


def columns(name):
    if name==PRIMARY:return REGULAR+VARIANTS
    if name in FEATURED:return REGULAR
    if name in ABLATE+PROBES:return ("Learned",)
    assert name in MODELS
    return ("Only",)


TRAINED=tuple(k+"."+p for k in MODELS for p in columns(k))
METHODS=TRAINED+STATIC
assert len(METHODS)==len(set(METHODS))and NOMINEE in METHODS
COMMON=tuple(n for n in TRAINED if n.split(".")[0]in PREVIOUS+NEW and n.split(".")[0]!=PRIMARY)
TARGETS=("trace","stack","fixed","adaptive","practical","same","single","ablation","study")
POOLS={
 "trace":("Trace",),"stack":("FullAKR","CenterAKR"),
 "fixed":tuple(k+".Only"for k in ORDINARY+SPATIAL+SPECIALIST)+STATIC,
 "adaptive":tuple(n for n in COMMON if n.split(".")[0]in ALTERNATE+CANDIDATES+NEW),
 "practical":COMMON+STATIC+tuple(PRIMARY+"."+k for k in DECODERS),
 "single":tuple(PRIMARY+"."+k for k in ARMS),
 "ablation":tuple(k+".Learned"for k in PROBES+ABLATE)+tuple(PRIMARY+"."+k for k in VARIANTS),
 "study":tuple(n for n in METHODS if n!=NOMINEE)}
REPLAY=tuple(key for key in FEATURED if key!=PRIMARY)
PANEL_GROUPS={"Porous":PANELS[1:],"Combined":("Sound",)+PANELS}
# In the combined estimate Sound receives 1/2. Repeated copies have
# identical bootstrap multiplicities. Each porous plane receives 1/4.


def manifest():
    return dict(before=BEFORE,seeds=SEEDS,clocks=CLOCKS,budget=BUDGET,sources=SOURCES,
                records=RECORDS,width=WIDTH,models=MODELS,new=EXTRA,arms=ARMS,static=STATIC,
                forced=FORCED,columns={k:columns(k)for k in MODELS},nominee=NOMINEE,
                panels=PANELS,sizes=SIZES,groups=GROUPS,shuffle=SHUFFLE,draws=DRAWS,
                bss=BSS,pools=POOLS,replay=REPLAY,decoders=DECODERS,mixes=PANEL_GROUPS)
