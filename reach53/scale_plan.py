"""Read only public data. Preserve all earlier methods and their original checkpoints."""
from .center_plan import KINDS,TICKS,PRIMARY,NEURAL as FROZEN,METHODS as ARCHIVED
from .wavelength import ARMS
PANELS=("Scatter","Rolls","Plume","Reaction","Active")
UNITS=(100,24,20,6,16)
NOMINEE="Wavelength"
NEURAL=FROZEN+ARMS
METHODS=NEURAL+KINDS
assert len(set(METHODS))==len(METHODS)==78
