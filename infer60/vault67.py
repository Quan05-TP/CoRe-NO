"""Cluster-only acquisition of reserved test files. No fit or outcome selection."""
from concurrent.futures import ThreadPoolExecutor
import json,sys,time
from pathlib import Path
import h5py
import numpy as np
from reach53 import archive as ar
from .deposit65 import fetch

ROOT="vault67a"
REPOS={
  "Channel": [
    "PINNeAPPle-Labs/thermal-channel-cfd",
    "463d5df173615afc59491c9342b69048e24f7dba"
  ],
  "Wake": [
    "PINNeAPPle-Labs/cylinder-wake-lbm",
    "37340fc039ad17589de45d6f7d4b93e7eaaa42b9"
  ],
  "Accretion": [
    "PINNeAPPle-Labs/blackhole-riaf-density-256",
    "58a29d57b439653be47ed4f72d7e5d6950355f52"
  ],
  "Source": [
    "HaomingLuo/AgentFEM-Controlled-Transient-Heat",
    "7533184a915085d0a4eee4bb17b4b54d37824c76"
  ],
  "Sphere": [
    "sada-group/active-turbulence",
    "4b8cdfb78424fa6c7b0a5fff41aa707beec997df"
  ]
}
PIN={
  "Channel": {
    "test_same_family.npz": "c23cec4f69980c5307e778e815d2ac31c57ca120cff286329587e98d68cf0d49",
    "test_unseen_sinusoid.npz": "f7e608698732c729454f7abaf94a9998f5ea0160ba10f2f15aec9f93e4faa5d1",
    "test_unseen_edge_steps.npz": "5c9502396710a3c5cad7f16e9bd936c2bd697e79b3bc0acf9a1a277426f79e9c"
  },
  "Wake": {
    "test.npz": "6c50430490bfd1493067cf016b11fb1073034f2ab5b6ca97afb09a40ac46e130"
  },
  "Accretion": {
    "ood_alpha0.3.npz": "35a4f1522e66d58d05eed6c099a0096696834c97ee60c14b283d40a2c63c8567",
    "test.npz": "2e455010eddec17985f369739a4d4a833735f3a0b8da358e568abd054cf6590a"
  },
  "Source": {
    "cohort.h5": "b7faeed25f1d3fba8d2993580401be5925c2840e7e8b99d15d4b17bee1da0060"
  }
}
EXPECTED=dict(Channel=3,Wake=1,Accretion=2,Source=1,Sphere=76)


def register(home,p):
    folder=home/ROOT
    f=folder/(p+".json")
    repo,sha=REPOS[p]
    if not f.exists():
        x=fetch("/api/datasets/"+repo+"/revision/"+sha+"?blobs=true")
        assert x["sha"]==sha and x["cardData"]["license"]=="cc-by-4.0"
        output=[]
        for r in sorted(x["siblings"],key=lambda r:r["rfilename"]):
            k=r["rfilename"]
            if not (k in PIN.get(p,{}) or
                    (p=="Sphere"and k.startswith("data/test/run_")and k.endswith(".h5"))):continue
            size=r["size"]
            sig=r["lfs"]["sha256"]
            assert len(sig)==64 and size==r["lfs"]["size"] and 0<size<90000000
            if p in PIN:assert PIN[p][k]==sig
            output.append(dict(file=Path(k).name,sha=sig,size=size,
                      url="/datasets/"+repo+"/resolve/"+sha+"/"+k))
        assert len(output)==EXPECTED[p]
        ar.put(f,output)
    entries=ar.get(f)
    assert len(entries)==EXPECTED[p]
    assert len({q["file"]for q in entries})==len({q["sha"]for q in entries})==len(entries)
    return entries


def obtain(home,p,item):
    f=home/ROOT/p/item["file"]
    if not f.exists():
        try:
            z=fetch(item["url"],item["size"],expected=item["sha"])
        except RuntimeError:
            n=item["size"]
            z=b"".join(fetch(item["url"],n,(i,min(n-i,2**21)))for i in range(0,n,2**21))
        assert ar.sha(z)==item["sha"]
        ar.write(f,z)
    assert ar.stamp(f)==item["sha"]
    return f


def show(path):
    if path.suffix==".npz":
        with np.load(path,allow_pickle=False)as d:
            print(path.name,d.files[:20],[(k,d[k].shape,str(d[k].dtype))for k in d.files if k in
              ("vorticity","fields","log10_rho_q","Re","t","run","seed","U","Q")],flush=True)
    else:
        out=[]
        with h5py.File(path,"r")as d:
            def note(k,r):
                if isinstance(r,h5py.Dataset):out.append((k,r.shape,str(r.dtype)))
            d.visititems(note)
        print(path.name,len(out),out[:34],flush=True)


def get(home):
    panels=list(REPOS)
    with ThreadPoolExecutor(5) as pool:reg=dict(zip(panels,pool.map(lambda p:register(home,p),panels)))
    print("manifest",{p:(len(z),sum(r["size"]for r in z))for p,z in reg.items()},flush=True)
    rows=[(p,r)for p in panels for r in reg[p]]
    with ThreadPoolExecutor(6)as pool:
        jobs=[pool.submit(obtain,home,p,r)for p,r in rows]
        for j,((p,r),f) in enumerate(zip(rows,jobs)):
            path=f.result()
            if r==reg[p][0]:show(path)
            if j<9 or j%10==9:print("stored",p,j+1,path.name,flush=True)
    manifest={p:ar.stamp(home/ROOT/(p+".json"))for p in panels}
    ar.put(home/ROOT/"manifest.json",manifest)
    print("complete",len(rows),ar.stamp(home/ROOT/"manifest.json"),flush=True)


if __name__=="__main__":get(Path(sys.argv[1]))
