"""Look only at checked catalogue fields and HDF5 container structures."""
from pathlib import Path
import io,re,h5py,requests,concurrent.futures
from .registry import ar

CATALOGUE={"temporal_pdes":("ayz2/temporal_pdes","f8f94987ec9a5ce2042b79c32aaa31b593185511"),
         "FM4PDE-pde-data":("XifengZhang/FM4PDE-pde-data","f5407e93f3fcfef4dc569dee42996701f9ab55e4")}


def entries():
    for nm,(repo,rev) in CATALOGUE.items():
        path=Path("sources170")/("meta187_"+nm+".json")
        if not path.exists():
            from .release170 import public
            public(Path("."),"/api/datasets/"+repo+"/revision/"+rev+"?blobs=true",path.name)
        doc=ar.get(path)
        assert (doc["id"],doc["sha"])==(repo,rev)
        for r in doc["siblings"]:
            p=r["rfilename"]
            if not (re.match('^(advection_diffusion|wave|heat|reaction_diffusion|nsnonbounded)/.*test.*h5$',p)
                    or re.match('^valid/(KolmFlow|NS|Burgers).*h5$',p)):continue
            assert r["size"]==r["lfs"]["size"]and re.fullmatch("[a-f0-9]{64}",r["lfs"]["sha256"])
            yield dict(name="datasets/"+doc["id"],origin=p,size=r["size"],rev=doc["sha"],start=0,sha=r["lfs"]["sha256"])


class Header(io.BytesIO):
    """Present the declared length, reject reads outside the header."""
    def __init__(self,z,total):
        super().__init__(z)
        self.size=total
        self.stop=len(z)
    def seek(self,offset,whence=0):
        if whence==2:return super().seek(self.size+offset)
        return super().seek(offset,whence)
    def readinto(self,target):
        if self.tell()+len(target)>self.stop:raise OSError(f"not in header {self.tell()} size {len(target)}")
        return super().readinto(target)


def catalog(e):
    target=e["origin"]
    a=0
    b=512*1024
    output=[]
    try:
        tail="/"+e["name"]+"/resolve/"+e["rev"]+"/"+target
        with requests.get("https://hf-mirror.com"+tail,headers={"Range":f"bytes=0-{b-1}","Accept-Encoding":"identity"},
                          timeout=(10,22),stream=True)as res:
            assert res.status_code==206 and res.headers["Content-Range"]==f"bytes 0-{b-1}/{e['size']}"
            data=Header(res.raw.read(b),e["size"])
        with h5py.File(data,"r")as h:
            def inspect(name,d):
                if isinstance(d,h5py.Dataset):output.append((name,d.shape,d.chunks,str(d.dtype)))
                else:output.append(("group",name))
                if len(output)>14:return True
            h.visititems(inspect)
        return target,output
    except Exception as exc:return target,output,type(exc).__name__,str(exc).split("https:")[0][:120]


if __name__=="__main__":
    with concurrent.futures.ThreadPoolExecutor(4)as pool:
        for res in pool.map(catalog,list(entries())):print(res,flush=True)
