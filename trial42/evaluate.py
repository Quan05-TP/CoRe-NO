"""Inspect completed cold forecasts after their combined commitment.

NumPy only. Physical grouping is sufficient for the two-level bootstrap.
Keep full precision. Retain phase moments before division and calibration
by seed. Neither the inference procedure nor the GPU queue imports this.
"""
import io,json,time
from pathlib import Path
import numpy as np
from . import layout as L,experiment as A,receipt as R
from span41 import measure as M

CODE="a2e9726c62928a7838958392b70ad757e7cc3fafd7e786d29e27a09706434580"
MASK="0de4a9814ec65b7cb64773ea16b7ea9d1b9c2fc281878ff693004acedcdc331b"
INPUT=("commit.json","truth.npy","labels.npy","order.npy")+tuple(k+".npy"for k in A.LOCAL)
OUTPUT=("trained","static","cal","basis","freq","perturb","rule","source")
PROJECTIONS=("OrderDense.Native","OrderDense.Combined","OrderDense.Pedestal",
             "OrderDense.Supported","OrderDense.Select","OrderDense.Caution","OrderDense.Full",
             "OrderDense.OrderNoCycle","OrderDense.OrderNoPhase","OrderDense.Rewind",
             "AxisMulti.Native","OrderFlow.Native","OrderHybrid.Native","OrderFast.Native",
             "Free.ExactFront","Free.BroadFront","Free.Combined","Cone.Combined",
             "Cone.Native","Cone.Full","Cone.Supported","Cone.Margin","Cone.Solo",
             "Chart.Native","Chart.Supported","Window.Native","Window.Supported",
             "Ports.Native","Ports.Supported","ConeFree.Native","ConePure.Native",
             "Inward.Native","Conv.Native","Free.Supported","Free.Full")
DIAGNOSTICS=("OrderDense","OrderHybrid","AxisMulti","OrderFast","OrderFlow","Cone","Free","Chart","Window","Ports","March","FullAKR","Inward","Conv")
SHIFTS=("Offset","Affine","Replace","Contrast")
PRIMARY={k:("Combined","Caution","Select")+(("Full","Fit","Verify","Robust","Margin","Hard","Supported")
            if k in ("OrderDense","Cone","Free") else ("Full","Margin","Supported"))for k in DIAGNOSTICS}


def dump(v):
    f=io.BytesIO()
    np.save(f,np.ascontiguousarray(v),allow_pickle=False)
    return f.getvalue()


def load(v):
    return np.load(io.BytesIO(v),allow_pickle=False)


def check(doc,expected):
    assert R.pin(doc)==R.digest(expected)
    gpu,local,mask=doc["gpu"],doc["cpu"],doc["release"]
    assert mask["protocol"]==R.pin(A.manifest()) and mask["order"]==L.ROWS
    assert set(local)==set(A.LOCAL)
    assert gpu["common"]["readings"]==mask["file"]==MASK and gpu["common"]["code"]==CODE
    for k,v in local.items():
        assert v["readings"]==MASK and v["model"]==k
        R.digest(v["digest"])
    return R.verify(gpu)


def unpack(path,digest,expected):
    b=R.unpack(path,digest,INPUT)
    doc=json.loads(b["commit.json"])
    check(doc,expected)
    labels=load(b["labels.npy"])
    layout=L.Layout(labels,load(b["order.npy"]))
    y=load(b["truth.npy"])
    assert y.shape==(A.RECORDS,160) and np.isfinite(y).all() and y.dtype==np.float32
    cpu={}
    for k in A.LOCAL:
        raw=b[k+".npy"]
        assert doc["cpu"][k]["digest"]==R.sha(raw)
        v=load(raw)
        assert v.shape==(A.RECORDS,16)and np.isfinite(v).all()and v.dtype==np.float64
        cpu[k]=v
    assert not np.any(cpu["Hold"])
    return layout,y,doc,cpu,R.sha(b["truth.npy"])


def tasks(extra):
    for k in extra:
        if k.split(".")[0]in A.MODELS:
            for b in A.CLOCKS:
                for i in range(8):yield [k,b,i]
        else:yield [k,"static",0]


def schema():
    probs=[k+"."+tag for k in DIAGNOSTICS for tag in PRIMARY[k]]
    return dict(cal=list(tasks(probs)),basis=list(tasks(PROJECTIONS)),
                freq=list(tasks(A.MODELS)),rule=list(tasks(DIAGNOSTICS)),
                source=list(tasks(("Free",))),perturb=list(tasks(A.MODELS+A.ORDER)))


def dims(layout):
    n=len(A.PANELS)
    arch=schema()
    return dict(trained=(2,8,len(A.TRAINED),layout.width),
                static=(len(A.STATIC),layout.width),
                cal=(len(arch["cal"]),n,2,len(M.CAL)),
                basis=(len(arch["basis"]),n,len(M.BANDS),len(M.DETAIL)),
                freq=(len(arch["freq"]),n,5,len(M.FREQUENCY)),
                rule=(len(arch["rule"]),n,len(M.REGIONS),len(M.GATE)),
                source=(1,n,len(M.FAMILIES),len(M.SUBSETS),len(M.SOURCE_DIAG)),
                perturb=(len(arch["perturb"]),n,len(SHIFTS)))


class Tables:
    def __init__(self,layout,y):
        self.layout=layout
        self.target=np.ascontiguousarray(y[:,R.CORE],dtype=np.float64)
        self.signal=M.P.feature(y)
        self.blocks={k:np.full(d,np.nan)for k,d in dims(layout).items()}
        self.lookup={k:{tuple(v):j for j,v in enumerate(table)}for k,table in schema().items()}
        self.done=set()

    def submit(self,names,clock,slot,values):
        assert len(values)==len(names) and values[0].shape==self.target.shape
        b=clock
        if b=="static":slot=0
        paths=[(k,b,slot)for k in names]
        assert len(set(paths))==len(names) and self.done.isdisjoint(paths)
        self.done.update(paths)
        x=np.stack([M.rms(a-self.target)for a in values],axis=-1)
        points=self.layout.group(x).T
        for name,risk in zip(names,points):
            if clock=="static":
                self.blocks["static"][A.STATIC.index(name)]=risk
            else:
                self.blocks["trained"][A.CLOCKS.index(b),slot,A.TRAINED.index(name)]=risk

    def view(self,name,key,b,slot):
        return self.blocks[name][self.lookup[name][key,b,slot if b!="static"else 0]]

    def averages(self,data):
        return np.stack([data[sl].mean(0)for sl in self.layout.slices.values()])

    def process(self,item,pred):
        i,k,b=item
        d={tag:v[self.layout.order]for tag,v in pred.items()}
        self.submit(A.names(k),b,i,[d[x]for x in A.columns(k)])
        if k in DIAGNOSTICS:
            for pos,sl in enumerate(self.layout.slices.values()):
                self.view("rule",k,b,i)[pos]=M.gate(d,self.target,sl)
                if k=="Free":self.view("source",k,b,i)[pos]=M.mechanisms(d,self.target,sl)
            for tag in PRIMARY[k]:
                out=self.view("cal",k+"."+tag,b,i)
                for pos,sl in enumerate(self.layout.slices.values()):
                    out[pos]=M.compare(d,tag,self.target,sl)
        for key in A.names(k):
            if key in PROJECTIONS:
                a=M.projection(self.target,d[key.split(".")[1]])
                self.view("basis",key,b,i)[:]=self.averages(a)
        if k in A.MODELS:
            a=M.moments(self.signal,d["Strip"])
            self.view("freq",k,b,i)[:]=self.averages(a)
        if k!="Free":
            a=np.stack([M.rms(d[m]-d["Native"])for m in SHIFTS],1)
            self.view("perturb",k,b,i)[:]=self.averages(a)

    def finalize(self,cpu):
        self.submit(A.LOCAL,"static",0,[cpu[x][self.layout.order]for x in A.LOCAL])
        assert self.done==set(map(tuple,tasks(A.METHODS)))
        validate(self.blocks,self.layout)
        return self.blocks


def validate(blocks,layout):
    for k,w in dims(layout).items():
        a=blocks[k]
        assert a.shape==w and a.dtype==np.float64
        if k=="cal":
            n=a[:,:,:,0]
            assert np.array_equal(n[:,:,0],np.tile(A.COUNTS,(len(a),1)))
            assert np.isfinite(n).all()and np.all((n[:,:,1]>=0)&(n[:,:,1]<=n[:,:,0]))
            mask=np.ones(len(M.CAL),dtype=bool)
            mask[M.CAL.index("auc")]=False
            assert np.isfinite(a[n>0][:,mask]).all()
            assert not np.isinf(a).any()
        else:assert np.isfinite(a).all(),k
        if k in ("trained","static","perturb"):assert a.min()>=0.
    np.testing.assert_allclose(blocks["rule"][:,:,:,0].sum(2),
                np.broadcast_to(A.COUNTS,blocks["rule"].shape[:2]))
    numbers=blocks["source"][0,:,:,:,0]
    np.testing.assert_allclose(numbers[:,:,0],np.broadcast_to(np.array(A.COUNTS)[:,None],numbers.shape[:2]))
    np.testing.assert_allclose(numbers[:,:,1]+numbers[:,:,2],numbers[:,:,0])
    hold=blocks["static"][A.STATIC.index("Hold")]
    for k,sl in layout.segments.items():
        assert np.isfinite(hold[sl]).all()


def export(dest,blocks,layout,header):
    data={k+".npy":dump(blocks[k])for k in OUTPUT}
    entry=dict(header,protocol=R.pin(A.manifest()),layout=layout.meta(),
               schema=R.pin(schema()),digests={k:R.sha(v)for k,v in data.items()})
    data["header.json"]=R.encode(entry)
    R.save(dest,data)
    return R.pin(entry),R.checksum(dest)


def fetch(path,digest,layout):
    keys=tuple(k+".npy"for k in OUTPUT)
    data=R.unpack(path,digest,keys+("header.json",))
    header=json.loads(data.pop("header.json"))
    assert header["digests"]=={k:R.sha(v)for k,v in data.items()}
    assert header["protocol"]==R.pin(A.manifest())and header["schema"]==R.pin(schema())
    assert header["layout"]==layout.meta()
    blocks={k:load(data[k+".npy"])for k in OUTPUT}
    validate(blocks,layout)
    return header,blocks


def pinned():
    base=Path(__file__).resolve().parents[1]
    pins=base/"pins.sha256"
    for line in pins.read_text().splitlines():
        h,k=line.split("  ")
        assert R.checksum(base/k)==h
    return R.checksum(pins)


def run(home,canonical,path,digest,dest):
    timer=time.perf_counter()
    script=pinned()
    assert R.checksum(home/("src"+CODE[:10])/"pins.sha256")==CODE
    assert R.checksum(home/"external42"/"readings.npy")==MASK
    layout,y,doc,cpu,signature=unpack(path,digest,canonical)
    tables=Tables(layout,y)
    folder=home/("job"+CODE[:10])
    for j,(key,s)in enumerate(R.keys()):
        info=doc["gpu"]["out"][s]
        assert R.read(folder/(s+".json"))==info
        data=R.read_forecast(folder/(s+".npz"),info)
        tables.process(key,data)
        if (j+1)%40==0:print("scored",j+1,round(time.perf_counter()-timer,1),flush=True)
    blocks=tables.finalize(cpu)
    header=dict(script=script,commitment=canonical,request=digest,target=signature,
                forecasts=len(tables.done),code=CODE,mask=MASK,files=j+1)
    a,h=export(dest,blocks,layout,header)
    print("final",header["forecasts"],dest.stat().st_size,round(time.perf_counter()-timer,1))
    return a,h
