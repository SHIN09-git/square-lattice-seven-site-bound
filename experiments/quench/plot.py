"""Draw the published trajectory curves and real-space snapshots from the CSV/NPZ files."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.ticker import NullLocator


TEMPS = (0.5, 0.8, 1.5)
COLORS = ("#176A81", "#B65519", "#7054A0")
MARKERS = ("o", "s", "^")
TICKS = [0, 1, 16, 256, 4096, 16384]


def trajectories(summary, output):
    with summary.open(encoding="utf-8") as stream:
        rows = [{k: float(v) for k, v in row.items()} for row in csv.DictReader(stream)]
    fig, panels = plt.subplots(2, 2, figsize=(11.8, 8))
    fig.subplots_adjust(left=.09, right=.97, bottom=.095, top=.86, hspace=.44, wspace=.28)
    panels = panels.ravel()
    titles = ("A   Downhill exchanges", "B   Error from dropping the eight-site term",
              "C   Guaranteed error of the six-site midpoint", "D   Exact six-site recovery at 16,384 sweeps")
    labels = ("Downhill bonds (%)", "Mean absolute error (pp)", "Mean interval half-width (pp)")
    metrics = ("p", "ae_low", "radius6")
    handles = []
    for i, (ax, metric) in enumerate(zip(panels, metrics)):
        for t, color, marker in zip(TEMPS, COLORS, MARKERS):
            series = [r for r in rows if r["L"] == 128 and r["T_over_Tc"] == t]
            x = np.array([r["sweeps"] for r in series])
            def y(key):
                return np.array([100*r[key] for r in series])
            line, = ax.plot(x, y(metric), lw=1.8, marker=marker, ms=4, markevery=2, color=color,
                            label=rf"$T/T_c={t:.2f}$")
            ax.fill_between(x, y(metric+"_ci025"), y(metric+"_ci975"), color=color, alpha=.18, lw=0)
            if i == 0:
                handles.append(line)
        ax.set_xscale("symlog", linthresh=1, linscale=.28, base=10)
        ax.set_xlim(-.04, 22000)
        ax.set_xticks(TICKS, ["0", "1", "16", "256", "4,096", "16,384"], fontsize=9)
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xlabel("Sweeps (proposals per site)")
        ax.set_ylabel(labels[i])
        ax.grid(axis="y", color="#D9DDE1", lw=.7)
        ax.set_axisbelow(True)
        ax.spines[["right", "top"]].set_visible(False)
    panels[0].set_yscale("log")
    panels[0].set_ylim(.055, 25)
    panels[0].set_yticks([.1, .3, 1, 3, 10, 20], [".1", ".3", "1", "3", "10", "20"])
    panels[1].set_ylim(-.28, 8.45)
    panels[1].axhline(100*5/64, color="#59636B", ls="--", lw=1)
    panels[1].text(.02, 7.8125-.16, "5/64  (7.8125 pp)", color="#44515B", va="top", fontsize=9,
                   transform=panels[1].get_yaxis_transform())
    panels[2].set_yscale("symlog", linthresh=.015, linscale=.6)
    panels[2].set_ylim(-.0035, 10)
    panels[2].set_yticks([0, .01, .1, 1, 7], ["0", ".01", ".1", "1", "7"])

    ax = panels[3]
    sizes = sorted({int(r["L"]) for r in rows})
    final = {(r["T_over_Tc"], int(r["L"])): (int(r["exact6_count"]), int(r["replicas"]))
             for r in rows if r["sweeps"] == 16384}
    values = np.array([[final[t, l][0]/final[t, l][1] for l in sizes] for t in TEMPS])
    ax.imshow(values, cmap="Blues", vmin=0, vmax=1, aspect="auto", interpolation="nearest")
    for i, t in enumerate(TEMPS):
        for j, length in enumerate(sizes):
            count, n = final[t, length]
            ax.text(j, i, f"{count}/{n}", ha="center", va="center", fontsize=12,
                    color="white" if count/n > .58 else "#193041")
    ax.set_xticks(range(len(sizes)), [str(l) for l in sizes])
    ax.set_yticks(range(len(TEMPS)), [f"{t:.2f}" for t in TEMPS])
    ax.set_xlabel("Lattice side length")
    ax.set_ylabel(r"$T/T_c$")
    ax.tick_params(length=0, pad=6)
    ax.spines[:].set_visible(False)
    for ax, title in zip(panels, titles):
        ax.set_title(title, loc="left", fontsize=12, fontweight="bold", pad=10)
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, .98), ncol=3, frameon=False,
               title=r"$128 \times 128$ trajectories in panels A–C   •   bands: pointwise 95% bootstrap intervals",
               title_fontsize=10)
    fig.savefig(output/"trajectories.png", dpi=175, facecolor="white")
    plt.close(fig)


def snapshots(data, output):
    with np.load(data, allow_pickle=False) as z:
        grids, times, temperatures = z["grids"], z["times"], z["temp_codes"]/100
    fig, axes = plt.subplots(len(temperatures), len(times), figsize=(10.8, 6.8))
    fig.subplots_adjust(left=.10, right=.99, bottom=.025, top=.92, wspace=.045, hspace=.055)
    colors = ListedColormap(["#F1E6CF", "#173B4B"])
    for i, t in enumerate(temperatures):
        for j, instant in enumerate(times):
            ax = axes[i, j]
            ax.imshow(grids[i, j], cmap=colors, vmin=0, vmax=1, interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            ax.spines[:].set_visible(False)
            if i == 0:
                ax.set_title(f"{int(instant):,} sweeps", fontsize=11)
            if j == 0:
                ax.set_ylabel(rf"$T/T_c$"+"\n"+f"{t:.2f}", rotation=0, labelpad=24, va="center", fontsize=11)
    fig.savefig(output/"snapshots.png", dpi=180, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--output", type=Path, default=Path("figures"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    trajectories(args.results/"summary.csv", args.output)
    snapshots(args.data/"snapshots.npz", args.output)
