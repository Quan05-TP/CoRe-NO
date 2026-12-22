"""Development replay for compatible saved weights, no access to test trajectories."""
from pathlib import Path
import sys,torch,json
from .fit import TRANSFER,diagnostics,op,readers,take
from . import wide,paired

def run(root,folder):
    torch.set_num_threads(1)
    data=wide.load(root,"oldDev","dev","cpu")
    result={}
    for path in (root/folder).glob("*.pt"):
        layout,arm=path.stem.split("_")
        m=torch.load(path,map_location="cpu",weights_only=True)
        i=paired.NAMES.index(layout)
        plan=paired.PLANS[i]
        net=op.Transport(m["prior"],plan,arm)if arm in TRANSFER else readers.Competitor(arm,plan)
        net.load_state_dict(m["weights"])
        net.eval()
        x,y=take(data,torch.as_tensor(paired.INDEX[i]))
        cohorts=dict(full=(x,y))
        for j in range(7):
            cohorts[str(j)]=x[j*10:(j+1)*10],y[j*10:(j+1)*10]
        result[path.stem]=diagnostics(net,cohorts)
    print("scored",len(result),flush=True)
    for k,v in sorted(result.items()):
        if k.endswith(("_Path","_AdaptiveLinear","_MLP")):
            print(k,*[round(u[0],2)for u in v.values()],flush=True)
    (root/(folder+"_recheck.json")).write_text(json.dumps(result,allow_nan=False))

if __name__=="__main__":run(Path(sys.argv[1]),sys.argv[2])
