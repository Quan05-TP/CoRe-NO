"""Pinned sources for the dedicated frontier cohort."""
from pathlib import Path
from dataclasses import replace
import itertools
import sys
from . import horizon_data as h
from .horizon_split import split
from .horizon_thermal import run

PANELS=("Scatter","Maze","Jump","Plume","Rolls")
COUNTS=(100,100,100,160,48)
UNITS=(100,100,100,20,24)
WINDOWS=(2700,2700,2700,2400,3456)
SAMPLES=tuple(itertools.product((37000,58000,89000,129000,182000,204000),(.99,1.63,2.66,3.36),range(2)))
START=(15970001,1801)
SEAL_PREVIOUS="a70a03703fceda91998925f78f1adaa2ec1d57e489a3babf20ffabc52620f1c6"


def inventory():
    files=list(h.inventory())
    scatter,maze=files[:2]
    def reserved(f,n):
        return replace(f,pos=n,url=f.url.replace("/valid/","/test/").replace(
            "_chunk_"+str(f.pos)+".","_chunk_"+str(n)+"."))
    yield reserved(scatter,36)
    yield reserved(maze,18)
    jump=reserved(scatter,18)
    url=jump.url.replace("inclusions","discontinuous").replace(
        "c17cd1d16fd351594ccea628e575650b404c4a91","1103c80a2975647674a07e08bcf5be0fe4c71ea1")
    yield replace(jump,panel="Jump",url=url)
    for f in files:
        if f.panel=="Plume":yield f


def work(f):
    if f.panel=="Plume":
        for j in range(24,32):yield 8*f.pos+j-24,j,f.pos
    else:yield from h.work(f)


def partition(root,previous,more,pilot,options,answers,audit):
    assert h.archive.stamp(more/"manifest.json")==SEAL_PREVIOUS
    split(root,previous,pilot,options,answers,audit,
          survey=(PANELS,COUNTS,UNITS,WINDOWS,SAMPLES,inventory,work),past=more,start=START)


if __name__=="__main__":
    mode=sys.argv[1]
    if mode=="retrieve":h.download(Path(sys.argv[2]),int(sys.argv[3]),inventory,work)
    elif mode=="simulate":run(Path(sys.argv[2]),int(sys.argv[3]),Path(sys.argv[4]),SAMPLES,START)
    elif mode=="split":partition(*map(Path,sys.argv[2:]))
    else:raise ValueError(mode)
