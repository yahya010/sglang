"""Mean decode speedup over the target alone, paper Table 1 (arXiv:2612.14420)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, PathPatch
from matplotlib.path import Path

rows = [("DFlash2", 2.82, 4.04), ("DSpark", 2.35, 3.26), ("MTP head", 2.17, 2.58)]
WIN, HD = "#2a78d6", "#eb6834"
INK, MUTED, GRID = "#0b0b0b", "#5f5e5a", "#e6e5e1"


def bar(x0, w, h, c, rx=0.03, ry=0.1):
    x1 = x0 + w
    v = [(x0, 0), (x1, 0), (x1, h - ry), (x1, h), (x1 - rx, h), (x0 + rx, h), (x0, h), (x0, h - ry), (x0, 0)]
    k = [Path.MOVETO, Path.LINETO, Path.LINETO, Path.CURVE3, Path.CURVE3, Path.LINETO, Path.CURVE3, Path.CURVE3, Path.CLOSEPOLY]
    return PathPatch(Path(v, k), facecolor=c, linewidth=0)


plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11})
fig, ax = plt.subplots(figsize=(7.2, 4.0), dpi=200)
w, gap = 0.34, 0.02
for i, (name, win, hd) in enumerate(rows):
    for x, v, c in ((i - w / 2 - gap / 2, win, WIN), (i + w / 2 + gap / 2, hd, HD)):
        ax.add_patch(bar(x - w / 2, w, v, c))
        ax.text(x, v + 0.07, f"{v:.2f}×", ha="center", va="bottom", fontsize=10, color=MUTED)
ax.set_xlim(-0.6, len(rows) - 0.4)
ax.set_ylim(0, 4.6)
ax.set_xticks(range(len(rows)), [r[0] for r in rows], color=INK)
ax.set_ylabel("Decode speedup over the target alone", color=INK)
ax.yaxis.grid(True, color=GRID, linewidth=0.8)
ax.set_axisbelow(True)
for s in ("top", "right", "left"):
    ax.spines[s].set_visible(False)
ax.spines["bottom"].set_color("#b8b7b0")
ax.tick_params(axis="both", length=0, colors=INK)
ax.set_title("Mean over targets and eight long-context datasets", loc="left", color=INK, fontsize=12, pad=26)
ax.legend(handles=[Patch(color=WIN, label="2K sliding window"), Patch(color=HD, label="HiDraft, same budget")],
          loc="upper right", bbox_to_anchor=(1.0, 1.13), ncol=2, frameon=False, fontsize=9.5, handlelength=1.2)
fig.tight_layout()
fig.savefig("/ephemeral/hidraft/fig/paper_speedup.png", facecolor="white")
