"""Identity audit. Initial frames are curator-only, never model inputs."""
from pathlib import Path
from collections import Counter
from .archive import get,put,stamp
from .catalogue import NAMES


def identifiers():
    from .curate import jobs
    from continuum25.scatter import prior
    old=set(prior())
    for name,fam,ch in [("Interface","discontinuous",10),("Inclusion","inclusions",26),
                        ("Interface","discontinuous",11),("Inclusion","inclusions",27)]:
        old.update(f"Acoustic-train-acoustic_scattering_{fam}_chunk_{ch}-{i:03d}"
                   for i in range(99 if ch==27 else 100))
    selected={"Acoustic-train-"+Path(f.url).stem+f"-{j:03d}"
              for name in ("Inclusion","Interface") for f,j,*_ in jobs(name)}
    assert len(selected)==200 and selected.isdisjoint(old)
    return len(old),len(selected)


def prior_hashes(work):
    def read(path,num):
        rows=[get(q)["initial"]for q in (work/path).glob("*.json")]
        assert len(rows)==num
        return rows
    smoke=read("h18/smoke/proof",152)+read("h46/sealed52/Buoyant",152)
    for item in sorted((work/"h32/records/index").glob("Smoke*.json")):
        smoke+=get(item)["facts"]["first"]
    assert len(smoke)==504
    acoustic=[q["sha256"]for q in get(work/"h14_data/acoustic/initial.json")["records"]]
    for batch,n in ((17,600),(18,600),(19,300)):
        acoustic+=read(f"h{batch}/materials/proof",n)
    acoustic+=read("h46/sealed52/Inclusion",99)+read("h46/sealed52/Interface",100)
    assert len(acoustic)==1827
    return set(smoke),set(acoustic)


def check(work,panels):
    from .curate import PUBLIC
    prev=prior_hashes(work)
    results={}
    current={}
    for name in PUBLIC:
        files=get(panels/f"{name}Sources.json")
        ids=[(d['proof']['url'],d['proof']['episode'])for d in files]
        h=[d["proof"]["initial"]for d in files]
        chunks=[d["proof"]["frames"]for d in files]
        assert len(set(ids))==len(ids)
        # Count identical initial density or pressure arrays even when
        # the PDE coefficients differ. Never remove identified matches.
        earlier=prev[0]if name=="Buoyant"else prev[1]if name in ("Interface","Inclusion")else set()
        current[name]=set(h)
        results[name]=dict(prior_hashes=len(earlier),same_as_prior=sum(s in earlier for s in h),
                           unique_initial=len(set(h)),unique_windows=len(set(chunks)),
                           count=len(h),max_repeat=max(Counter(h).values()))
    results["paired_acoustic"]=len(current["Interface"]&current["Inclusion"])
    put(panels/"overlap.json",results)
    return results
