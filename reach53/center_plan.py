"""Only the exterior has a deployment-time acquisition channel."""
from .witness_plan import packets,PRIMARY,read,KINDS,TICKS,METHODS as ARCHIVED
from .witness_plan import NEURAL as FROZEN

PANELS=("Scatter","Rolls","Plume")
UNITS=(100,24,20)
ARMS=("PartitionFocus","Partition","NoProductFocus","FlowFocus","RelayFocus",
      "EqualFocus","LeadOnly","CenterOnly")
NEURAL=FROZEN+ARMS
METHODS=NEURAL+KINDS
NOMINEE="PartitionFocus"
assert len(set(METHODS))==len(METHODS)==70
