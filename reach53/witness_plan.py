"""One clean packet (75 scalars) for every method, 12 layouts at lag zero."""
from .cut_plan import PRIMARY,read,packet
from .protocol import NEURAL as ORIGINAL
from .kernel import KINDS
from .witness import NAMES

PANELS=("Wave","Rolls","Plume","Interface3D")
UNITS=(100,24,19,9)
NEURAL=ORIGINAL+NAMES
METHODS=NEURAL+KINDS
NOMINEE="Witness"
TICKS=("time","fixed")
assert len(set(METHODS))==len(METHODS)==62


def packets(source,panel):
    d=read(source,panel)
    for j in range(len(PRIMARY)):
        # In the clean condition the availability mask is deterministic.
        x,m=packet(d["x"],d["t"],"clean","Wave",j)
        assert m.all()
        yield x,m
