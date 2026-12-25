"""Fixed measurement and processing interface, including direct controls."""
import torch
from torch import nn
from . import routed, admission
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
        self.rule=admission.Selection(mode,data)
        self.baseline=base
        self.register_buffer("core",torch.as_tensor(T.I.CORE.copy(),dtype=torch.long))

    def source(self,x):
        if self.baseline=="H28":
            ans=self.model.details(x)
            return ans[0],torch.cat([ans[1],ans[2],ans[3].flatten(1),ans[4],ans[5],ans[6]],1)
        return self.model(x)

    def propose(self,x):
        y,q=self.source(x)
        if self.training:return y,q,None
        core=y.index_select(1,self.core)/40.
        mu,v=self.rule(x,core)
        return y.index_copy(1,self.core,(mu*40.).to(y)),q[:,:6],v

    def forward(self,x):
        if self.training:return self.source(x)
        return self.propose(x)[:2]


def build(mode,kind,data=None):
    style=kind.split(".")[-1]
    if style in REFERENCE:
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
    else:
        model,loss=routed.build(mode,style,data)
        branch="H29"

    def objective(p,y,q,net):
        return loss(p,y,q,net.model)

    return Reader(model,mode,data,style,branch),objective
