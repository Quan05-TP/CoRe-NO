"""H45 followup. The original H43 and H44 packages are read-only."""
from design43 import protocol as A
from alias44 import protocol as B
SOURCE="0b8fc5a49755589c4b8cf53324749dc03b0f4e911fab34702dd548ef38f925cf"
PRIOR="7b23b227eb61c71dffc78bbeb5716700553ff3b96448ff6f5e5062c30f3161c8"
SEEDS=A.SEEDS
BUDGET=A.BUDGET
SOURCES=A.SOURCES
WIDTH=A.WIDTH
CLOCKS=A.CLOCKS
FIT=("Evolve","Credible","DualExact","NoScene","NoSignal","NoEvidence",
     "NoGram","NoLatent","NoNull","SparsePair","UniformFit","DualBlind")
PRIMARY="Evolve"
FEATURED=FIT[:4]
REGULAR=("Learned","Open","0","1","2","3")
VARIANTS=("Only","Weight","Bayes","NoNull","NoWave","NoDrift","Clean","Invert")
CLASSICAL=("Ridge","Nystrom","FullAKR","CenterAKR")
STATIC=tuple(f"{k}R{c}" for c in (2,8)for k in CLASSICAL)
REUSE=(A.NOMINEE,B.NOMINEE)
SIZES={"h43":A.RECORDS,"h44":B.RECORDS}
CODES={"h43":SOURCE,"h44":PRIOR}
assert len(FIT)==12==len(set(FIT)) and not set(FIT)&set(B.MODELS)
assert SEEDS==B.SEEDS and BUDGET==B.BUDGET and SOURCES==B.SOURCES and WIDTH==B.WIDTH


def columns(key):
    if key==PRIMARY:return REGULAR+VARIANTS
    if key in FEATURED:return REGULAR
    if key in FIT:return ("Learned",)
    assert key in STATIC
    return ("Only",)


def schedule(slot):
    j=slot*len(FIT)//len(SEEDS)
    return FIT[j:]+FIT[:j]


def manifest():
    return dict(codes=CODES,primary=PRIMARY,seeds=SEEDS,budget=BUDGET,fit=FIT,
                columns={k:columns(k)for k in FIT+STATIC},sources=SOURCES,width=WIDTH,
                sizes=SIZES,clocks=CLOCKS,static=STATIC,featured=FEATURED)
