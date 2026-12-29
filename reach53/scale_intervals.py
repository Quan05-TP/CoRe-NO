"""Descriptive CPU check on the old Wave and Rolls panels, by native pitch and interval."""
from .compass_dev import archive,packets,build,loss,decompose,align,Path
import sys
from .cut_plan import read
from .span_score import rows
import torch, numpy as np

if __name__=="__main__":
    torch.set_num_threads(2)
    home=Path(sys.argv[1])
    cut=Path(sys.argv[2])
    names=["Wavelength","NoContrast","RelayPlain","NoProductFocus","HalfWeight","FixedLoss","OutputOnly","EdgeOnly"]
    a=archive.get(home/"waves545171.json")
    wr=[]
    for k in ["Rolls","Wave"]:
     y=archive.load(cut/(k+"Answer.npz"),archive.get(cut/"manifest.json")[k]["targets"])["target"].astype("d")
     x=np.stack([v for v,_ in packets(cut,k)])[8:]
     public=torch.from_numpy(x.reshape(-1,84))
     scale=read(cut,k)["scale"]
     for name in names:
        st=torch.load(home/(name+"545171.pt"),map_location="cpu",weights_only=True)
        m=build(name).cpu().eval()
        with torch.no_grad():
         for t in ("time","fixed"):
          m.load_state_dict(st[t])
          p=torch.cat([m(v)[:,0]for v in public.split(512)]).numpy().reshape(4,-1,16).astype("d")
          e=loss(p-y)
          l=loss(y)
          v=e.sum((0,1))/(4*l.sum(0))
          assert abs(v[0]-a['rows'][name][t][k]["14"]["spatial"])<1.e-5
          for z in sorted(set(scale)):
           mask=scale==z
           for step in (0,1,2):
            lay=list(range(4)) if not step else [step-1,step+1]
            r=e[lay][:,mask].sum((0,1))/(len(lay)*l[mask].sum(0))
            coef=align(decompose(y[mask],p[lay][:,mask]).sum((0,1)))[ "cosine" ][1]
            wr.append(dict(panel=k,scale=int(z),method=name,clock=t,step=step,spatial=r[0],full=r[1],cosine=coef))
        print(k,name,flush=True)
    rows(Path(sys.argv[3])/"intervals.csv",wr)
