"""Cold transfer. Import every method and both budgets without changing them."""
from span41.protocol import (
    PREVIOUS,SEEDS,CLOCKS,BUDGET,PROFILES,FAMILIES,COMMON,RECENT,SELECT,ACTIVE,
    MORE,MODELS,roster,ADJUST,NATURAL,DETAIL,EXPERIMENT,AUDIT,TWOSTAGE,ORDER,
    STANDALONE,STAT,SIZES,AUX,PHASE,FROZEN,SENSITIVITY,columns,plans,target,
    LOCAL,NOMINEE,NATIVE,SHARED,OPTIONS,SECONDARY,INTEREST,DRAWS,names,TRAINED,
    STATIC,METHODS,PRIOR,MATCHED,BARE,PRACTICAL,CURRENT,POOLS,files)
from . import protocol as P

BEFORE="496096568fbc5fcddb23caf0f08e842412df971e6643f885d19a98fce6e28f14"
SCHEDULE="cb07eb3fc40f24b0d4648c69ad878107895ed913b194a4b1f6af6b7431d507c5"
RECORDS=P.N
PANELS=P.TASKS
COUNTS=tuple(180*n for n in P.SIZES)
GROUPS=(30,20,20,4,20)
COMPOUNDS={
    "transfer":dict(zip(PANELS,(.25,.125,.125,.25,.25))),
    "velocity":dict(zip(PANELS[1:],(1/6,1/6,1/3,1/3)))}
PAIRED=42155351
NAMESPACE="H42_1"
assert sum(COUNTS)==RECORDS and all(n%g==0 for n,g in zip(COUNTS,GROUPS))
assert len(METHODS)==1359 and NOMINEE=="OrderDense.Combined"


def groups():
    return PANELS


def manifest():
    return dict(namespace=NAMESPACE,nominee=NOMINEE,models=list(MODELS),
        seeds=list(SEEDS),clocks=list(CLOCKS),budget=BUDGET,families=list(FAMILIES),
        methods=list(METHODS),comparisons={k:list(v)for k,v in POOLS.items()},
        counts=dict(zip(PANELS,COUNTS)),groups=dict(zip(PANELS,GROUPS)),
        summaries=COMPOUNDS,draws=DRAWS,seed=PAIRED,fit=BEFORE,schedule=SCHEDULE)
