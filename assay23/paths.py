"""Register the signed depth models in the historical screening driver."""
import sys
from pathlib import Path
from . import laboratory as L, origin as O

F=L.register


def register(tag,mode,d,h,k,depth,b):
    if tag in O.RULES:
        return O.Reader(mode,d,tag,h,k,depth),lambda m,x,y:O.loss(m,x,y,b*10//16)
    return F(tag,mode,d,h,k,depth,b)


if __name__=="__main__":
    L.register=register
    L.run(*map(Path,sys.argv[1:4]),sys.argv[4],sys.argv[5].split(","),
        list(map(int,sys.argv[6].split(","))),*map(int,sys.argv[7:]))
