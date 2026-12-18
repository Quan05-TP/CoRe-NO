"""Two diagnostics from noninitial SpecFlow checkpoints at the same seeds."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from .verify import read


def draw(root):
    tasks=["Acoustic","RB","CFD","Maze"]
    names=["Acoustic inclusions","Thermal convection","Compressible flow","Acoustic maze"]
    probes=read(root/"results"/"trained.csv")
    results=read(root/"results"/"errors.csv")
    exterior=[]
    center=[]
    for t in tasks:
        p=[r for r in probes if r["arm"]=="SpecFlow" and r["task"]==t]
        e={r["arm"]:float(r["center_pooled_skill"]) for r in results if r["task"]==t}
        exterior.append(100*(1.-sum(float(r["sq"]) for r in p)/sum(float(r["energy"]) for r in p)))
        center.append(100*e["SpecFlowUpdated"])
    fig,ax=plt.subplots(figsize=(10.6,4.8),dpi=160)
    fig.subplots_adjust(left=.22,right=.925,top=.71,bottom=.20)
    y=np.arange(4)[::-1]
    ax.axvline(0,color="#94a3b8",lw=1)
    ax.grid(axis="x",color="#e2e8f0",lw=.9)
    ax.set_axisbelow(True)
    ax.set_yticks(y,names)
    ax.set_ylim(-.56,3.55)
    ax.tick_params(length=0,labelcolor="#314459",pad=8)
    for spine in ax.spines.values():
        spine.set_visible(False)
    for v,offset,color,label in [(exterior,.16,"#0a766c","Exterior"),(center,-.16,"#5849ad","Blind center")]:
        bars=ax.barh(y+offset,v,.24,color=color,label=label)
        ax.bar_label(bars,labels=[f"{x:+.2f}%" for x in v],padding=5,color=color,fontsize=9)
    ax.set_xlim(min(-7,min(center)-8),max(60,max(exterior)+9))
    fig.text(.042,.89,"Does exterior prediction transfer to the blind center?",size=17,weight="bold",color="#142942")
    fig.text(.042,.815,"SpecFlow before fallback   /   Pooled MSE reduction against zero change   /   Higher is better",
             size=10.5,color="#445469")
    ax.legend(loc="lower right",bbox_to_anchor=(1,1),frameon=False,ncol=2)
    fig.text(.042,.042,"Exterior uses the last two observed increments. Center uses the next two frames’ difference. The horizons and sites differ.",
             fontsize=9,color="#47556b")
    fig.savefig(root/"transfer.png")
    plt.close(fig)


if __name__=="__main__":
    draw(Path(__file__).parent)
