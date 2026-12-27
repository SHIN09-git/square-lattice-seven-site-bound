"""Draw the observed gain in half-width and the design sample's local intervals."""
from fractions import Fraction as Q
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt, ticker

HERE = Path(__file__).resolve().parent


def records(path):
    with path.open(encoding="utf8") as stream:
        return list(csv.DictReader(stream))


def main():
    dark = "#17354c"
    rust = "#b84316"
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.85), gridspec_kw={"width_ratios": [1.12, 1]})
    fig.subplots_adjust(left=.065, right=.947, top=.805, bottom=.18, wspace=.37)
    for ax in (a, b):
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, labelsize=10, pad=7, colors=dark)
    rows = records(HERE / "order_summary.csv")
    series = [("", "Initial", dark, "o"), ("150", "1.5", "#007a79", "s"),
              ("80", "0.8", rust, "D"), ("50", "0.5", "#6c5595", "^")]
    a.set_xscale("log", base=2)
    a.set_yscale("log")
    a.grid(axis="y", color="#d4e1e7", lw=.8)
    for code, label, colour, marker in series:
        values = [(int(r["L"]), float(r["gain_pp"])) for r in rows if r["T_percent"] == code]
        x, y = zip(*values)
        a.plot(x, y, lw=2.1, marker=marker, markersize=6, color=colour)
        a.text(580, y[-1], label if not code else label+r" $T_c$", va="center",
               color=colour, fontsize=10, weight="bold")
    a.set_xlim(27, 865)
    a.set_ylim(.008, 2.)
    a.set_xticks([32, 64, 128, 256, 512], [32, 64, 128, 256, 512])
    a.set_yticks([.01, .02, .05, .1, .2, .5, 1, 2], ["0.01","0.02","0.05","0.1","0.2","0.5","1","2"])
    a.yaxis.set_minor_locator(ticker.NullLocator())
    a.set_xlabel("Side length L", color=dark, labelpad=9)
    a.text(0, 1.17, "A    Gain from adding triples", transform=a.transAxes,
           weight="bold", color=dark, fontsize=14)
    a.text(0, 1.065, "Mean reduction in half-width (percentage points)",
           transform=a.transAxes, color="#435f72", fontsize=10.5)
    prior = records(HERE.parent / "experiments/quench/results/terminal_order_bounds.csv")
    old, = [r for r in prior if (r["L"], r["T_over_Tc"], r["replica"]) == ("128", "0.8", "0")]
    target, = [r for r in records(HERE / "two_orders.csv") if
               (r["L"], r["T_percent"], r["replica"], r["sweep"]) == ("128", "80", "0", "16384")]
    y = int(target["down"])
    assert y == 149
    b.axvline(y, ls="--", lw=1.5, color=rust)
    b.grid(axis="x", color="#d4e1e7", lw=.8)
    for k in range(2, 7):
        if k <= 3:
            lo, hi = [int(target[f"n{k}_{tail}"]) for tail in ("lo", "hi")]
        else:
            lo, hi = [int(Q(old[f"p{k}_{tail}"])*32768) for tail in ("lo", "hi")]
        b.plot([lo, hi], [k, k], lw=4.5, color=dark, solid_capstyle="round")
        b.plot([lo, hi], [k, k], color=dark, lw=0, marker="o", markersize=7)
        b.text(hi+57, k, f"{lo:,} – {hi:,}" if lo != hi else "149", va="center",
               fontsize=11, weight="bold", color=dark)
    b.set_yticks(list(range(2, 7)), [f"{k} sites" for k in range(2, 7)])
    b.set_xticks([0, 500, 1000, 1500], ["0", "500", "1,000", "1,500"])
    b.set_xlim(-40, 1960)
    b.set_ylim(6.46, 1.54)
    b.text(0, 1.17, "B    One sample with 149 downhill bonds", transform=b.transAxes,
           weight="bold", color=dark, fontsize=13.5)
    b.text(0, 1.065, r"128 × 128, 0.8 $T_c$, replica 0, sweep 16,384",
           transform=b.transAxes, color="#435f72", fontsize=10.5)
    b.set_xlabel("Downhill bonds out of 32,768", color=dark, labelpad=9)
    fig.savefig(HERE / "orders.png", dpi=148, bbox_inches="tight", pad_inches=.22)
    plt.close(fig)


if __name__ == "__main__":
    main()
