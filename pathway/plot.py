"""Rebuild the depth profile from the sealed aggregate errors."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
from .verify import read


def draw(root):
    rows=read(root/"results"/"errors.csv")
    env={(r["task"],r["arm"]):r for r in rows}
    tasks=[("Acoustic","Acoustic inclusions"),("RB","Thermal convection"),
           ("CFD","Compressible flow"),("Maze","Acoustic maze")]
    palette=[("Trace","#5e6c7f"),("SpectralProbe","#90620b"),("PairRoute","#007b75"),
             ("Cone","#485dbc"),("DelayRoute","#b93154")]
    fig,axes=plt.subplots(2,2,figsize=(11.6,7.6),dpi=150)
    x=np.arange(3)
    for ax,(task,title) in zip(axes.flat,tasks):
        def obs(arm):
            return np.array([float(env[task,arm]["change_"+k]) for k in ("edge","core","center")])
        ax.set_title(title,loc="left",fontsize=12,pad=12,weight="bold",color="#192e47")
        ax.axhline(0,c="#26394d",lw=.9,zorder=2)
        for j,(arm,color) in enumerate(palette):
            change=100*(1-obs(arm)/obs("Hold"))
            ax.bar(x+.157*(j-2),change,width=.136,label=arm,color=color,zorder=3)
        ax.set_xticks(x,["Outer band","Inner 6×6","Center 4×4"])
        ax.set_xlim(-.5,2.5)
        ax.margins(y=.15)
        ax.tick_params(axis="both",labelsize=9,colors="#445469",length=0,pad=6)
        ax.grid(axis="y",color="#e6ecf0",lw=.85,zorder=0)
        for p in ax.spines.values():
            p.set_visible(False)
    fig.subplots_adjust(left=.082,right=.97,bottom=.12,top=.766,hspace=.58,wspace=.21)
    fig.text(.055,.935,"Reconstructing motion inside a blind region",size=19,weight="bold",color="#13283d")
    fig.text(.056,.892,"Mean trajectory RMSE reduction vs zero change (%)    /    Positive values improve on zero change",
             size=11,color="#415670")
    fig.legend(*axes.flat[0].get_legend_handles_labels(),loc="upper left",bbox_to_anchor=(.046,.866),
               ncol=5,frameon=False,fontsize=10)
    fig.text(.056,.035,"64 trajectories per panel  •  8 seeds  •  Axis scales differ  •  The outer band covers the first two cell layers. Inner regions overlap.",
             fontsize=9,color="#526579")
    fig.savefig(root/"depth.png")
    plt.close(fig)


if __name__=="__main__":
    draw(Path(__file__).parent)
