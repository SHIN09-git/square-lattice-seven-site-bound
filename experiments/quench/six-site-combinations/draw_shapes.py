"""Draw the five frozen six-site observables, preserving their orientation."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D

from local_model import HORIZONTAL
from recompute import PICKED


def draw():
    root = Path(__file__).resolve().parent
    chinese = next((f for f in ("Microsoft YaHei", "Noto Sans CJK SC", "SimHei")
                    if f in font_manager.get_font_names()), None)
    if chinese:
        plt.rcParams["font.family"] = [chinese, "DejaVu Sans"]
    fig, axes = plt.subplots(1, 5, figsize=(10.6, 2.45))
    fig.subplots_adjust(left=.025, right=.975, bottom=.22, top=.82, wspace=.15)
    active, empty, line, bond = "#156174", "#909CA2", "#D7DFE1", "#AB591A"
    for ax, name in zip(axes, PICKED):
        mask = int(name[1:])
        for i, (x, y) in enumerate(HORIZONTAL):
            for u, v in HORIZONTAL[i+1:]:
                if abs(x-u)+abs(y-v) == 1:
                    ax.plot([x, u], [y, v], color=line, lw=1.5, zorder=1)
        ax.plot([0, 1], [0, 0], color=bond, lw=4, zorder=2, solid_capstyle="round")
        for j, (x, y) in enumerate(HORIZONTAL):
            on = bool(mask & (1 << j))
            ax.scatter(x, y, s=113, facecolor=active if on else "white",
                       edgecolor=active if on else empty, linewidth=1.6, zorder=3)
        ax.set_aspect("equal")
        ax.set_xlim(-1.37, 2.37)
        ax.set_ylim(-1.35, 1.35)
        ax.set_title(name, fontweight="bold", fontsize=13, color="#172E36", pad=9)
        ax.axis("off")
    labels = (("计数的六个位置", "邻域内的其余位置", "候选交换键") if chinese else
              ("Six observed sites", "Other sites in the stencil", "Proposed exchange bond"))
    handles = [Line2D([], [], ls="", marker="o", ms=8, mfc=active, mec=active),
               Line2D([], [], ls="", marker="o", ms=8, mfc="white", mec=empty),
               Line2D([], [], color=bond, lw=3)]
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(.5, .015), ncols=3,
               frameon=False, columnspacing=2.5, fontsize=10)
    fig.savefig(root/"five_shapes.png", dpi=175, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    draw()
