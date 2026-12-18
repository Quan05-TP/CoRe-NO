"""Same prior, data, nine validation opportunities and accepted update cap per arm."""
from pathlib import Path
import time
import json
import sys
from types import SimpleNamespace
from unittest.mock import patch
import torch
from resolve import fair
from evolve import panel, clockfit
from latent import base
from . import ensemble


ARMS = ensemble.ARMS + fair.ARMS


class TrainMixture(ensemble.Ensemble):
    def forward(self, x):
        return self.distribution(x) if self.training else super().forward(x)


def build(arm,mask):
    if arm in ensemble.ARMS:
        return TrainMixture(arm)
    return fair.build(arm,mask)


def objective(pred, y):
    if not isinstance(pred,tuple):
        return base.loss(pred,y)
    p, w = pred
    m = (w[:,:,None,None]*p).sum(1)
    field = ensemble.energy(p,w,y)
    change = ensemble.energy(p[:,:,1]-p[:,:,0],w,y[:,1]-y[:,0])
    return base.loss(m,y)+.25*(field+.5*change).mean()


def fit(arm,tensors,seed):
    torch.manual_seed(seed)
    zero = build(arm,panel.MASK).cuda()
    group = SimpleNamespace(ARMS=ARMS,build=build)
    with patch.multiple(clockfit,net=group,_loss=objective,_rmse=fair.joint):
        trained, history, info = clockfit.fit(arm,*tensors,panel.MASK,seed,cap=12.)
    _, selected, values = fair.choose(zero,trained,*tensors[2:])
    for row in info["checks"]:
        row["joint"] = row.pop("rmse")
    info["best_updated_joint"] = info.pop("best_rmse")
    info.update(validation=[values[0],*history],selected_step=info["best_step"] if selected else 0)
    return trained,info


def work(public,root,slot):
    if slot not in panel.SEEDS or torch.cuda.device_count()!=1:
        raise ValueError("one visible GPU required")
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.set_num_threads(1)
    root.mkdir(exist_ok=True,parents=True)
    hashes = {a.__name__:panel.sha(a.__file__) for a in
              (ensemble,clockfit,fair,base,fair.common,fair.signed,panel)}
    hashes["driver"] = panel.sha(__file__)
    for task in ("Acoustic","RB","CFD"):
        tr,t = fair.source_data(public,task,"train")
        val,v = fair.source_data(public,task,"val")
        arrays = [torch.as_tensor(x,device="cuda") for x in tr+val]
        for j in range(len(ARMS)):
            arm = ARMS[(j+slot)%len(ARMS)]
            key = f"{task}.{arm}.{slot}"
            pt, receipt = root/(key+".pt"),root/(key+".json")
            if receipt.is_file():
                old = json.loads(receipt.read_bytes())
                if old["sha256"]!=panel.sha(pt) or old["code"]!=hashes or old["inputs"]!={**t,**v}:
                    raise ValueError("incompatible restart")
                continue
            print("start",key,flush=True)
            start = time.perf_counter()
            trained,info = fit(arm,arrays,slot)
            torch.cuda.synchronize()
            info.update(task=task,inputs={**t,**v},code=hashes,wall_with_zero=time.perf_counter()-start,
                        params=sum(p.numel() for p in trained.parameters() if p.requires_grad))
            with pt.open("xb") as f:
                torch.save(trained.state_dict(),f)
            info.update(sha256=panel.sha(pt))
            with receipt.open("x") as f:
                json.dump(info,f)
            print("done",key,info["steps"],info["selected_step"], round(info["wall_with_zero"],2),flush=True)
    print("complete",slot,flush=True)


if __name__=="__main__":
    work(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
