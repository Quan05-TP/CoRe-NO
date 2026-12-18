"""Exploratory order intervention for all models, applied during fitting too."""
import sys
from pathlib import Path

import torch

from . import worker


original=worker.build


class Reorder(torch.nn.Module):
    def __init__(self,arm,mask):
        super().__init__()
        self.model=original(arm,mask)
        self.register_buffer("order",torch.tensor([3,2,1,0,4]))

    def forward(self,x):
        return self.model(x.index_select(1,self.order))


if __name__=="__main__":
    worker.build=Reorder
    worker.CAP=6.
    worker.work(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]),["time"],worker.ARMS)
