"""Render exact site and bond data on the square torus, including edge wraps."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
import numpy as np
from pathlib import Path

from verify import HIGH, LOW, encode, index, word


def panel(ax,data,title):
    spins = word(encode(data))
    z = np.array([[spins[index(x-y,y)] for x in range(12)] for y in range(12)])
    d = sum((z!=np.roll(z,k,i)).astype(int) for k in (1,-1) for i in (0,1))
    lines = []
    count = 0
    for x in range(12):
        for y in range(12):
            for u,v in ((x+1,y),(x,y+1)):
                if z[y,x]!=z[v%12,u%12] and d[y,x]+d[v%12,u%12]>=6:
                    lines.append([(x,y),(u,v)])
                    count += 1
                    if u==12 or v==12:
                        dx,dy = (12 if u==12 else 0),(12 if v==12 else 0)
                        lines.append([(x-dx,y-dy),(u-dx,v-dy)])
    ax.imshow(z,cmap=ListedColormap(["#223E58","#E6EEF2"]),interpolation="nearest",vmin=-1,vmax=1)
    ax.add_collection(LineCollection(lines,colors="#ED5C19",linewidths=2.6,capstyle="round",zorder=4))
    ax.set_xlim(-.5,11.5)
    ax.set_ylim(11.5,-.5)
    ax.set_axis_off()
    ax.set_title(f"{title}     {count} / 288",loc="left",weight="bold",fontsize=15,color="#17344C",pad=11)
    return count


if __name__=="__main__":
    fig,(left,right) = plt.subplots(1,2,figsize=(9.2,5.3))
    fig.subplots_adjust(left=.024,right=.976,bottom=.125,top=.894,wspace=.09)
    assert panel(left,HIGH,"A")==96
    assert panel(right,LOW,"B")==0
    cues = [Line2D([],[],marker="s",color=c,lw=0,ms=12) for c in ("#223E58","#E6EEF2")]
    cues.append(Line2D([],[],lw=2.6,color="#ED5C19"))
    fig.legend(cues,["Spin −1","Spin +1","Energy-lowering exchange"],loc="lower center",
               ncols=3,frameon=False,fontsize=11,bbox_to_anchor=(.5,.01))
    fig.savefig(Path(__file__).with_name("pair.png"),dpi=150)
    plt.close(fig)
