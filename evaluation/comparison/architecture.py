"""Draw the RankWalk schematic using a three-subject example."""
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from compare import ROWS

FIG = ROWS / "Figures"
INK, TEAL, BLUE, GOLD, GRAY = "#162e44", "#007669", "#45659d", "#bf631d", "#637585"
mpl.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7, "text.color": INK,
                     "axes.labelcolor": INK, "axes.edgecolor": "#a7b5c3",
                     "axes.spines.top": False, "axes.spines.right": False,
                     "xtick.color": INK, "ytick.color": INK, "axes.linewidth": .55,
                     "pdf.fonttype": 42, "xtick.major.size": 2, "ytick.major.size": 2})


def save(fig, name):
    fig.savefig(FIG / (name + ".pdf"), bbox_inches="tight", pad_inches=.025,
                metadata={"CreationDate": None})
    plt.close(fig)


def overview():
    fig, ax = plt.subplots(figsize=(7.1, 2.25))
    fig.subplots_adjust(0, 0, 1, 1)
    ax.set(xlim=(0, 100), ylim=(0, 31))
    ax.axis("off")

    def label(x, y, text, color=INK, bold=False, size=7.3):
        ax.text(x, y, text, ha="center", va="center", color=color, fontsize=size,
                weight="bold" if bold else "normal")

    def arrow(a, b, color=GRAY):
        ax.annotate("", b, a, arrowprops=dict(arrowstyle="-|>", color=color,
                    shrinkA=0, shrinkB=0, lw=1, mutation_scale=7))

    def panel(x, y, w, h, color):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=.15,rounding_size=1",
                     edgecolor=color, facecolor=mpl.colors.to_rgba(color, .045), linewidth=.7))

    for x, name in [(8.5, "Observations"), (31, "Temporal graphs"), (58, "Contrastive learning"),
                    (88, "Clustering")]:
        label(x, 29.5, name, bold=True, size=8.2)
    panel(.5, 6, 16, 16, GRAY)
    for color, vals in zip([TEAL, BLUE, GOLD], [[13, 14, 17], [9, 10, 13], [14, 12, 9]]):
        ax.plot([3.5, 8.5, 13.5], vals, "o-", color=color, lw=1.1, ms=3.3)
    label(8.5, 19.8, "Marker values", bold=True, size=7)
    for x, t in zip([3.5, 8.5, 13.5], ["1", "2", "3"]):
        label(x, 7.6, t, size=6.4)
    label(8.5, 4.2, "Visit", size=7)
    for j, (y, col, title) in enumerate([(21, TEAL, "Marker levels"), (7.5, BLUE, "Deviations")]):
        panel(21, y-5.8, 20, 11.6, col)
        label(31, y+4.1, title, col, True)
        arrow((16.65, 17.5-7*j), (20.8, y), col)
        xx = [24.5, 31, 37.5]
        yy = [y+1.6, y-1.25, y-4.1]
        for x, (a, b) in zip(xx, [(1, 0), (1, 0), (1, 2)] if not j else [(1, 2)]*3):
            ax.plot([x, x], [yy[a], yy[b]], "--", color=col, lw=1, zorder=1)
        for t, c in zip(yy, [GOLD, TEAL, BLUE]):
            ax.plot(xx, [t]*3, color=GRAY, lw=.7, zorder=2)
            ax.scatter(xx, [t]*3, color=c, edgecolors="white", linewidths=.5, s=17, zorder=3)
        # Two possible walks from the same first visit. Only selected edges are shown.
        target = yy[2 if j else 0]
        sign = -1 if j else 1
        ax.scatter(xx[0], yy[1], s=41, facecolor="none", edgecolor=INK, linewidth=.75, zorder=4)
        arrow((xx[0], yy[1]+sign*.65), (xx[0], target-sign*.45), INK)
        arrow((xx[0]+.5, target), (xx[1]-.5, target), INK)
        arrow((41.2, y), (45.2, y), col)
        panel(45.4, y-5.8, 25.2, 11.6, col)
        label(58, y+3.45, "Jaccard-biased walks", col, True)
        label(58, y, "Rank-weighted pairs")
        label(58, y-3.5, "GCN and aggregation")
        arrow((70.9, y), (76.1, 16.9-3*j), col)
    panel(76.4, 10.9, 23.2, 9, INK)
    label(88, 17.1, "Concatenate", bold=True)
    label(88, 13.8, "and standardize")
    arrow((88, 10.6), (88, 7.2))
    label(88, 5.4, r"$k$-means", bold=True)
    label(88, 2.1, "Patient groups")
    save(fig, "architecture")


overview()
