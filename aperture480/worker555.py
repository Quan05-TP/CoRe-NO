"""Start one assigned slot. Keep BP and pressure queues separated."""
from pathlib import Path
import sys
from confirm555 import run,directory
if __name__=='__main__':
    folder,slot,track=Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3]
    assert folder==directory(folder.parent,track)
    run(folder.parent,track,slot)
