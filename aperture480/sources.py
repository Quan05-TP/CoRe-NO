"""Pin public methods, not data, in a private dependencies directory outside Git."""
from pathlib import Path
import argparse, hashlib, requests, json, time, concurrent.futures as cf, os
PIN = dict(omni=("olivierstam4/PA_OmniNet","2850c8554a794f7c00441285ea1bf2016246a835"),
           oadat=("firatozdemir/oadat-evaluate","200b7e905456d642c54d4fac48602b3166cc727a"))
OMNI=["models/nn/"+f+".py" for f in ("layers","unet_backbone","vmap")]+["models/pairwise_conv_avg_model.py"]
STEPS={"scd_ss32,vc":65000,"scd_ss32,ms":60000,"swfd_ss32,sc":55000,"swfd_ss32,ms":70000}

def get(url, raw=False):
    for i in range(5):
        try:
            r=requests.get(url,headers={'Accept':'application/vnd.github.raw+json'} if raw else {},timeout=(9,80))
            r.raise_for_status()
            return r.content
        except requests.RequestException:
            if i==4:raise
            time.sleep(2**i)

def dest(task):
    return f'pretrained_models/{task}/serialized_model_step_{STEPS[task]}'

def pull(out,k):
    repo,ref=PIN[k]
    attrs=json.loads(get(f"https://api.github.com/repos/{repo}/git/trees/{ref}?recursive=1"))
    assert attrs["sha"]==ref and not attrs["truncated"]
    meta={x["path"]:x for x in attrs["tree"] if x["type"]=="blob"}
    wanted=OMNI if k=="omni" else [dest(task)+"/"+part for task in STEPS for part in
                        ("saved_model.pb","variables/variables.index","variables/variables.data-00000-of-00001")]
    def one(f):
        target=out/k/f
        target.parent.mkdir(exist_ok=True,parents=True)
        data=target.read_bytes() if target.exists() else get(f"https://api.github.com/repos/{repo}/git/blobs/{meta[f]['sha']}",True)
        blob=hashlib.sha1(b"blob "+str(len(data)).encode()+b"\0"+data).hexdigest()
        if len(data)!=meta[f]["size"] or blob!=meta[f]["sha"] or data.startswith(b"version https://git-lfs"):
            raise ValueError(f)
        if not target.exists():
            with target.open('xb') as fw:fw.write(data)
        print('ok',f,len(data),flush=True)
        return f,hashlib.sha256(data).hexdigest()
    with cf.ThreadPoolExecutor(3)as pool:
        results=dict(pool.map(one,wanted))
    manifest=dict(repo=repo,commit=ref,sha256=results)
    (out/(k+".json")).write_text(json.dumps(manifest,sort_keys=True)+'\n')

def check(out,k):
    meta=json.loads((out/(k+".json")).read_text())
    assert (meta["repo"],meta["commit"])==PIN[k]
    for f,h in meta["sha256"].items():
        assert hashlib.sha256((out/k/f).read_bytes()).hexdigest()==h

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    p.add_argument("method",choices=list(PIN))
    a=p.parse_args()
    pull(a.out,a.method)
    check(a.out,a.method)
