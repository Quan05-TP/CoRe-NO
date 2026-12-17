"""Replay the two fixed hard-case historical controls on uncut development centers."""
from .hxldc_center import (Path, argparse, json, np, perf_counter, pins as base_pins,
                           digest, paths, load, reference, SEEDS, LAYOUTS, error, hashlib)
from .hxldc_challenge import HARD,pins as hard_pins,block_bridge,block_range


def pins():
    return dict(hard_pins(),hxldc_center_controls=digest(Path(__file__)))


def run(root,out,task):
    out.mkdir(parents=True,exist_ok=False)
    arm=HARD[task][1]
    method=block_bridge.evaluate if arm=='matched' else block_range.fit
    files=paths(root,task)
    plan=dict(task=task,pins=pins(),hashes=[digest(f) for f in files],arm=arm,
              cap_seconds=60,seeds=SEEDS,layouts=LAYOUTS,steps=320,sensors=0)
    (out/'plan.json').write_text(json.dumps(plan,indent=2))
    train,z,y,sd,g=load(root,task)
    (out/'group_order').write_text(hashlib.sha256('|'.join(sorted(g)).encode()).hexdigest())
    with (out/'rows.jsonl').open('x') as f:
        for i,seed in enumerate(SEEDS):
            for layout in LAYOUTS:
                axis=i%2
                s=reference(train,seed,layout)
                total=0.
                preds=[]
                for lo in range(0,len(g),16):
                    sub={k:v[lo:lo+16] for k,v in z.items()}
                    for m,val,info in method(s,sub,0,axis):
                        if m==arm:
                            preds.append(val)
                            total+=info['seconds']
                            break
                pred=np.concatenate(preds)
                if pred.shape!=y.shape or not 0<total<=plan['cap_seconds']:
                    raise ValueError('bad shape or budget')
                avg,groups=error(pred,y,z['w'],sd,g)
                channel=np.sqrt((((pred-y)/sd)**2).mean(1)).mean(0)
                r=dict(task=task,seed=seed,layout=layout,axis=axis,model=arm,
                       rmse=avg,groups=groups,channels=channel.tolist(),seconds=total,
                       labels=s['y'].shape[1],count=y.shape[1])
                f.write(json.dumps(r,allow_nan=False)+'\n')
                f.flush()
                print(task,seed,layout,round(total,3),flush=True)
    if pins()!=plan['pins'] or [digest(f) for f in files]!=plan['hashes']:
        raise ValueError('source changed')
    (out/'complete').write_text('ok')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--task',choices=tuple(HARD),required=True)
    a=p.parse_args()
    run(a.root,a.out,a.task)
