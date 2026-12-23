"""Curator's second fresh cohort. Do not transfer response data to a GPU node."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
import sys
from ..h15 import acoustic,maze
from ..h17 import materials
from ..h16 import sound
STARTS=(("inclusions",22),("discontinuous",6),("maze",8))

def files():
    used=sound.history.exclusions()|set(sound.history.plan()["groups"]["test"])
    used.update(r["group"]for extra in (True,False)for r in acoustic.selection(extra))
    used.update(r["group"]for r in sound.selection())
    used.update(r["name"]for r in materials.files())
    used.update(r[0]for r in maze.plan())
    out=[]
    for kind,first in STARTS:
        for k in range(first,first+2):
            if kind=="maze":
                if k in (1,2,12,13,14,15,16,17,18,19):raise ValueError("reserved maze")
                group="Maze-train-chunk_"+str(k)
                url=maze.M["prefix"]+"chunk_"+str(k)+".hdf5"
                steps,total=202,maze.M["size"]
            else:
                group="Acoustic-train-acoustic_scattering_"+kind+f"_chunk_{k}"
                url=acoustic.url(kind,k,"train")
                steps,total=102,acoustic.TOTAL
            if any(s.startswith(group+"-")for s in used):raise ValueError("historical file")
            for j in range(100):
                out.append(dict(name=group+f"-{j:03d}",episode=j,archive=k,group=kind,
                    url=url,frames=steps,total=total))
    return out

def collect(root,workers):
    rows=files()
    urls={r["url"]:r["group"]for r in rows}
    def check(url):
        if urls[url]=="maze":return maze.header(url)
        return acoustic.check_header(root/"materials",url)
    with ThreadPoolExecutor(workers)as pool:
        list(pool.map(check,urls))
        pending={pool.submit(materials.gather,root,v):v["name"]for v in sorted(rows,key=lambda q:q["episode"])}
        bad=[]
        for i,f in enumerate(as_completed(pending)):
            try:f.result()
            except Exception as e:
                print(pending[f],str(e)[:120],flush=True)
                bad.append(pending[f])
            if (i+1)%25==0:print(i+1,"of",len(rows),"bad",len(bad),flush=True)
        if bad:raise ValueError(("retry",len(bad)))
if __name__=="__main__":collect(Path(sys.argv[1]),int(sys.argv[2]))
