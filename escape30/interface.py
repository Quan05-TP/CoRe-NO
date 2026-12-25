"""Fixed measurement and processing interface, including direct controls."""
import torch
from torch import nn
from inverse29 import routed
from . import carry,council,innovation
from continuum25 import trial as T
from transport28 import kernel as V

REFERENCE={
    "SymWide":"Strong.SymWide","Symmetric":"Strong.Symmetric",
    "Recurrent":"Strong.Recurrent","Cross":"Strong.Cross",
    "Fourier":"Reference.Fourier","Conv":"Reference.EncoderDecoder",
    "DeepONet":"Reference.BranchTrunk","Attention":"Reference.Attention",
    "Dense":"Reference.Perceptron","Operator":"Reference.Operator",
    "Intense":"Strong.Intensive","OldFlow":"Observer.Flow","Inward":"Response.Inward"
}
OLD={"Anchor","Tangent","Strong","Mirror","General","ControlWide"}


class Reader(nn.Module):
    def __init__(self,model,mode,data,style,base):
        super().__init__()
        self.style=style
        self.model=model
        self.baseline=base
        self.register_buffer("core",torch.as_tensor(T.I.CORE.copy(),dtype=torch.long))

    def source(self,x):
        if self.baseline=="H28":
            ans=self.model.details(x)
            return ans[0],torch.cat([ans[1],ans[2],ans[3].flatten(1),ans[4],ans[5],ans[6]],1)
        return self.model(x)

    def forward(self,x):
        p,q=self.source(x)
        return (p,q) if self.training else (p,q[:,:6])

    def forecast(self,x):
        if self.baseline=="New":
            p,q,v,cloud,_=self.model.outputs(x)
            views=v.index_select(2,self.core)/40.
            particles=cloud/40.
        else:
            p,q=self.source(x)
            # When a direct baseline does not export distinct
            # orientations it supplies a degenerate conditional law.
            if self.style in ("SymWide","Symmetric","Intense","SymMetric","SymCore"):
                assert q.shape[1]>=646
                views=q[:,6:646].reshape(len(q),4,160).index_select(2,self.core)/40.
            else:
                views=(p.index_select(1,self.core)[:,None]/40.).expand(-1,4,-1)
            particles=views
        return p/40.,q[:,:6],particles,views


def build(mode,kind,data=None):
    style=kind.split(".")[-1]
    if style.startswith("Raw"):
        style=style[3:]
    if style in ("SymMetric","SymCore"):
        model,loss=T.S.build(mode,style,data)
        branch="external"
    elif style in REFERENCE:
        name=REFERENCE[style]
        if name=="Observer.Flow":
            from response26 import observer
            model,loss=observer.build(mode,name,data)
        else:
            model,loss=T.create(mode,name,data)
        branch="external"
    elif style in OLD:
        name="WideDirect" if style=="ControlWide" else style
        model,loss=V.build(mode,"Transfer."+name,data)
        del model.rule
        branch="H28"
    elif style.startswith("Past"):
        model,loss=routed.build(mode,style[4:],data)
        branch="H29"
    else:
        branch="New"
        if style.startswith("Carry"):
            model,loss=carry.build(mode,style[5:],data)
        elif style.startswith("Council"):
            model,loss=council.build(mode,style[7:],data)
        else:
            model,loss=innovation.build(mode,style,data)

    def objective(p,y,q,net):
        return loss(p,y,q,net.model)

    return Reader(model,mode,data,style,branch),objective
