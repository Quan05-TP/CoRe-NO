"""Shared, data-free description of the prespecified experiment."""
PREVIOUS="793a641a529ff77463c789f18d5accd564aa5119f8bd610b3ba9895812e65593"

SEEDS=(3810811,3810817,3810823,3810831,3810843,3810849,3810853,3810859)
CLOCKS=("fixed","time")
BUDGET=dict(steps=32768,batch=128,limit=300.,quantum=512,lr=.00041)
RECORDS=16298
PROFILES=("native","contrast")
FAMILIES=(118784,190464,270336)
COMMON=("March","Transport","Regress","SymWide","LiftNative","PastWideDirect",
        "Conv","Fourier","DeepONet","Attention")
RECENT=("TravelTrim","TravelBig","JetTime","NoVector","FlowJet","Cues",
        "DispDirect","RelayNative","ShellDirect","FloorAux")
SELECT=("Chart","ChartDirect","Flight","Branch","Aperture","Inward")
ACTIVE=("Cone","ConeFree","ConePure","ConeDirect","ConeNoJet","ConeNoScale",
        "ConeNoPhase","ConePrior","Window","WindowFree","WindowNoGain",
        "Ports","PortsDirect","PortsNoPhase")
MORE=("ControlWide","Anchor","DynamicCouple","NoStatic","Intense","Recurrent","Cross","SymMetric")
MODELS=ACTIVE+COMMON+SELECT+RECENT+MORE
assert len(MODELS)==len(set(MODELS))==48
assert len(set(SEEDS))==8


def roster(slot):
    return MODELS[(slot*7)%len(MODELS):]+MODELS[:(slot*7)%len(MODELS)]


ADJUST=("Full","Verify","Robust","Model","Identified","Margin","Hard",
        "Supported","WideKL","Nominal","NoWitness","Solo")
NATURAL=("Native","Contrast","Replace","Offset","Affine")
DETAIL=("NoArrival","NoWave","NoFlow","NoCatalog","NoBands","NetOnly",
        "Reverse","NoAgreement","NoClock","NoMeta","Wide","Short","Conservative","Square")
EXPERIMENT=("Cone","Chart","March")
AUDIT=("Early","Impute","Reflect")
TWOSTAGE=tuple(k for k in SELECT if k!="Inward")
ORDER=("Ridge","Nystrom","FullAKR")
STANDALONE=("Envelope","Pulse","Edge","Atlas","Catalog","Motion","Arrival","ArrivalReverse",
            "Packet","Grid","Backward","Moving","SteadyGrid","Counter",
            "Level","LevelFirst","LevelOld","Change","ChangeFirst","ChangeOld")
STAT=("Posterior","Evidence","Scale","Certificate")
SIZES=dict(Posterior=19,Evidence=14,Scale=18,Strip=160,Certificate=11,Reveal=32,Fit=18,Checks=36)
AUX=("Reveal","Fit","Checks")
PHASE=("Flip","Delay","Advance")

FROZEN={
    "Cone":("Flip","Back","Delay","Advance","NoCone","NoSkip","NoPhase","NoLag","NoJet"),
    "Window":("Flip","Back","Delay","Advance","NoCone","NoSkip","NoPhase","NoGain"),
    "Ports":("Reverse","ReverseDepth","Delay","Advance","NoPhase","NoLink","Direct")}
SENSITIVITY=("OneBand","Nonnegative")


def columns(name):
    if name=="Free":
        return STANDALONE+ADJUST+DETAIL+SENSITIVITY
    if name in ORDER:return NATURAL+ADJUST
    assert name in MODELS,name
    return NATURAL+ADJUST+(DETAIL if name in EXPERIMENT else ())+(
        AUDIT if name in TWOSTAGE else ())+(PHASE if name=="Flight"else ())+(FROZEN.get(name,()))+(
        SENSITIVITY if name in EXPERIMENT else ())


def plans(slot):
    keys=[]
    if slot==0:keys.append(("Free","static"))
    if slot<len(ORDER):keys.append((ORDER[slot],"static"))
    return keys+[(m,c)for m in roster(slot)for c in CLOCKS]


def target(root,slot,name,clock):
    return root/"out"/str(slot)/(name+"_"+clock)


PANELS=("Room","Air","Piv","Benard10000","Benard100000","Benard1000000","Mantle")
COUNTS=(5120,5760,513,1620,1620,1620,45)
GROUPS=(32,1,3,12,12,12,1)
HEAT=PANELS[3:6]
COMPOUNDS={
    "transfer":dict(Room=.5,**{k:1./6 for k in HEAT}),
    "heat":{k:1./3 for k in HEAT},
    "measured":dict(Air=.5,Piv=.5)}
LOCAL=("Hold","Trace","TraceJ0","GappyPOD","LSE","Localized",
       "Circular","Spherical","Directed","Drift")
NOMINEE="Cone.Supported"
NATIVE="Cone.Native"
SHARED=COMMON+RECENT+MORE+SELECT
OPTIONS=("Native","Contrast")+ADJUST
SECONDARY=(NATIVE,"Cone.Full","Cone.Margin","Cone.Solo","Cone.NoWitness","Cone.WideKL","Cone.Nominal",
           "Cone.OneBand","Cone.Nonnegative","Free.Supported","Free.Margin","Free.Full",
           "Chart.Margin","Chart.Supported","March.Supported","Inward.Supported","Conv.Supported",
           "Window.Supported","Window.Native","Ports.Supported","Ports.Native",
           "ConeFree.Supported","ConePure.Supported","ConePrior.Supported","ConeDirect.Supported")
INTEREST=ACTIVE+SELECT+("March","SymWide","NoStatic","DynamicCouple","TravelTrim","Transport",
                        "Regress","Conv","Free","FullAKR")
DRAWS=10000
PAIRED=38120371
NAMESPACE="H38_1"
assert sum(COUNTS)==RECORDS


def names(k,choices=None):
    return tuple(k+"."+j for j in (columns(k)if choices is None else choices))


TRAINED=tuple(h for k in MODELS for h in names(k))
STATIC=tuple(h for k in ("Free",)+ORDER for h in names(k))+LOCAL
METHODS=TRAINED+STATIC
assert len(set(METHODS))==len(METHODS)
assert NOMINEE in METHODS
assert set(SECONDARY)<=set(METHODS)
assert all(len(plans(i))==96+(i==0)+(i<3)for i in range(8))
PRIOR=tuple(h for k in SHARED for h in names(k,OPTIONS))
MATCHED=tuple(k+".Supported"for k in SHARED)
BARE=tuple(k+".Native"for k in SHARED)
PRACTICAL=PRIOR+LOCAL+names("Free",STANDALONE+ADJUST)+tuple(
             h for k in ORDER for h in names(k,OPTIONS))
CURRENT=tuple(k for k in METHODS if k!=NOMINEE and
              (k in STATIC or k.split(".")[1]in OPTIONS+DETAIL+SENSITIVITY))
POOLS=dict(practical=PRACTICAL,matched=MATCHED,bare=BARE,current=CURRENT,
           static=tuple(k for k in STATIC if k in PRACTICAL),
           trace=("Trace",),stack=("FullAKR.Native",),hold=("Hold",),
           prior=("Free.Identified",),neural=("Free.Supported",),all=tuple(k for k in METHODS if k!=NOMINEE))
assert len(SHARED)==34 and len(PRIOR)==476 and len(PRACTICAL)==560
assert all(set(v)<=set(METHODS)and NOMINEE not in v for v in POOLS.values())


def groups():
    return ("Room",)+HEAT


def files():
    for slot in range(8):
        for name,clock in plans(slot):
            yield slot,name,clock


def manifest():
    return dict(namespace=NAMESPACE,nominee=NOMINEE,models=list(MODELS),
        seeds=list(SEEDS),clocks=list(CLOCKS),budget=BUDGET,families=list(FAMILIES),
        methods=list(METHODS),comparisons={k:list(v)for k,v in POOLS.items()},
        counts=dict(zip(PANELS,COUNTS)),groups=dict(zip(PANELS,GROUPS)),
        summaries=COMPOUNDS,draws=DRAWS,seed=PAIRED)
