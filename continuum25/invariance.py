"""Post-fit input-isolation audit, outside all measured optimization."""
import copy,contextlib
import torch


@contextlib.contextmanager
def precision(tf):
    prev=torch.backends.cuda.matmul.allow_tf32
    conv=torch.backends.cudnn.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32=tf
        torch.backends.cudnn.allow_tf32=tf
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32=prev
        torch.backends.cudnn.allow_tf32=conv


def output(model,x):
    a,b=model(x)
    if a.shape!=(len(x),160)or b.shape[1]<6 or not torch.isfinite(a).all()or not torch.isfinite(b).all():
        raise ValueError("invalid output")
    return torch.cat((a,b),1)


def describe(x,y,atol=.0003,rtol=.0005):
    d=(x-y).abs()
    return [float(d.max()),int((d>atol+rtol*x.abs()).sum())]


def compare(net,x,strict):
    ref=output(net,x)
    args=(2.e-8,2.e-8)if strict else (.0003,.0005)
    p=output(net,x.flip(0)).flip(0)
    # Replace all other records, then remove them. A permutation by
    # itself would miss symmetric batch-wide means and pooling.
    ix=len(x)//2
    alt=x.flip(0).clone()
    alt[:ix]=x[-1]
    alt[ix+1:]=x[0]
    alt[ix]=x[ix]
    w=output(net,alt)
    h=output(net,x[ix:ix+1])
    stats=[describe(ref,p,*args),describe(ref[ix],w[ix],*args),describe(ref[ix],h[0],*args)]
    if any(v[1]for v in stats[:2])or (strict and stats[2][1]):
        raise ArithmeticError(("isolation",str(x.dtype),stats))
    return stats


@torch.no_grad()
def audit(model,views):
    model.eval()
    rows=[]
    with precision(True):
        for x in views:
            a=output(model,x)
            p=output(model,x.flip(0)).flip(0)
            q=output(model,x.contiguous())
            rows.append(dict(stride=list(x.stride()),tf_mixed=describe(a[:,:166],p[:,:166]),
                             tf_same=describe(q[:,:166],p[:,:166]),
                             tf_layout=describe(a[:,:166],q[:,:166])))
    with precision(False):
        exact=copy.deepcopy(model).eval().double()
        from . import channels as C
        if isinstance(getattr(exact,"net",None),C.Direct):
            # The development-only Readout control forces FP32 in its
            # read and score heads. Repeat that computation in FP64.
            base=exact
            def exact(x):
                m=base.net
                s=m.trunk(base.prepare(x))
                y=m.read(m.coeff(s))
                z=y.index_select(-1,m.core).detach()
                return y,m.probe(torch.cat((s.detach(),z,z.abs()),1))
            x=views[0].contiguous()
            torch.testing.assert_close(output(exact,x.double()).float(),output(model,x),
                                       atol=3.e-4,rtol=5.e-4)
        for row,x in zip(rows,views):
            a=output(model,x)
            x=x.contiguous()
            row["fp32_layout"]=describe(a,output(model,x))
            row["fp32"]=compare(model,x,False)
            row["fp64"]=compare(exact,x.double(),True)
    print("isolation",[(round(v['tf_mixed'][0],6),v['tf_mixed'][1],v['tf_same'][1],
          v['fp32'][0][1],v['fp64'][2][1])for v in rows],flush=True)
    return rows
