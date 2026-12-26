"""A single fresh model per fit. Interventions do not cause refits."""
from design43 import screen
from . import protocol as P
from . import witness,benefit,orbit,forecast,carrier,roots,response


def create(key,bank):
    if key in P.PREVIOUS:return screen.create(key,bank)
    if key==P.PRIMARY:return response.Reader(bank,key,strength=.35)
    if key=="Witness":return witness.Reader(bank,key)
    if key=="Benefit":return benefit.Reader(bank,key)
    if key=="Hybrid":return orbit.Reader(bank,key)
    if key=="Tested":return forecast.Reader(bank,key)
    if key in ("Carry","Misalign","Empty"):return carrier.Reader(bank,key)
    if key in ("AdaptiveRoot","Blind"):return roots.Reader(bank,key)
    raise KeyError(key)
