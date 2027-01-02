"""Each GPU independently checks its sealed outputs, then publish one inventory.

No label loader or automatic unlock. A crash before a shard is complete
requires reading that shard again. On resume, previously written arrays are
also verified by the inference code. The index is checked again at release.
"""
import sys,json,time
from pathlib import Path
from ledger529 import pieces,inspect,inventory
from effects import publish
from stage import sha,put

def load(plan):
    obj=json.loads(plan.read_bytes())
    assert obj['split']=='test' and obj['release']=='OADAT' and list(pieces(obj))
    return obj['jobs']

def part(root,plan,slot):
    jobs=load(plan)[str(slot)]
    items=[]
    h=sha(plan)
    for s in jobs:
        row=inspect(root,s,rehash=True)
        items.append(row)
        print('verified',slot,row['folder'],row['token'],row['files'],flush=True)
    assert sha(plan)==h
    put(root/f'part{slot}.json',dict(slot=slot,plan=h,items=items))
    print('rehashed',slot,len(items),flush=True)

def collect(root,plan):
    jobs=load(plan)
    result=[]
    for i in range(8):
        record=json.loads((root/f'part{i}.json').read_bytes())
        assert record['plan']==sha(plan) and record['slot']==i
        specs=jobs[str(i)]
        assert len(record['items'])==len(specs)
        for spec,row in zip(specs,record['items']):
            assert {k:row[k]for k in spec}==spec
            result.append(row)
    return sorted(result,key=lambda r:(r['track'],r['folder'],r['token']))

def combine(root,plan):
    h=sha(plan)
    signed=collect(root,plan)
    rows=inventory(root,plan,rehash=False)
    current=[a for a in rows if a['folder']!='native']
    assert sorted(current,key=lambda r:(r['track'],r['folder'],r['token']))==signed
    assert sha(plan)==h and len(signed)+4==len(rows)
    table=root/'commitment.csv'
    publish(table,rows)
    put(root/'commitment.json',dict(release='OADAT',split='test',table=sha(table),plan=h,
          count=len(rows),total_files=sum(r['files']for r in rows)))
    print('commitment',sha(table),h,len(rows),flush=True)

if __name__=='__main__':
    assert __debug__
    root,action,plan=Path(sys.argv[1]),sys.argv[2],Path(sys.argv[3])
    if action=='combine':combine(root,plan)
    else:
        from batched540 import run
        slot=int(action)
        assert slot in range(8)
        run(root,slot,plan,'test')
        part(root,plan,slot)
