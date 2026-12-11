import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import PathPatch
from matplotlib.path import Path


def top_rounded_bar(x0, w, h, color, rx=0.04, ry=0.18):
    """Bar with rounded top corners and a square base on the axis."""
    x1 = x0 + w
    verts = [(x0, 0), (x1, 0), (x1, h - ry), (x1, h), (x1 - rx, h), (x0 + rx, h), (x0, h), (x0, h - ry), (x0, 0)]
    codes = [Path.MOVETO, Path.LINETO, Path.LINETO, Path.CURVE3, Path.CURVE3, Path.LINETO, Path.CURVE3, Path.CURVE3, Path.CLOSEPOLY]
    return PathPatch(Path(verts, codes), facecolor=color, linewidth=0)

# RULER 64K acceptance length (mean over 6 tasks), NVIDIA B200, greedy; hidraft_bench/b200/REPORT.md §3.3
rows = [
    ("Qwen3.8-27B\nDFlash2", 3.42, 8.05),
    ("Qwen3.8-27B\nDSpark", 5.29, 5.38),
    ("Qwen3.8-27B\nMTP", 3.68, 3.67),
    ("Flash-Next\nDFlash2", 3.21, 3.64),
    ("Flash-Next\nMTP (QSA)", 3.69, 3.64),
]
NATIVE, HIDRAFT = "#2a78d6", "#eb6834"
INK, MUTED, GRID = "#0b0b0b", "#5f5e5a", "#e6e5e1"

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11})
fig, ax = plt.subplots(figsize=(9, 4.2), dpi=200)
fig.patch.set_facecolor("white"); ax.set_facecolor("white")
w, gap = 0.36, 0.02  # bar width, surface gap between paired bars
for i, (label, nat, hid) in enumerate(rows):
    for x, v, c in ((i - w / 2 - gap / 2, nat, NATIVE), (i + w / 2 + gap / 2, hid, HIDRAFT)):
        ax.add_patch(top_rounded_bar(x - w / 2, w, v, c))
        ax.text(x, v + 0.12, f"{v:.2f}", ha="center", va="bottom", fontsize=9.5, color=MUTED)
ax.set_xlim(-0.6, len(rows) - 0.4); ax.set_ylim(0, 9)
ax.set_xticks(range(len(rows)), [r[0] for r in rows], color=INK)
ax.set_ylabel("Acceptance length τ\n(tokens accepted per verify)", color=INK)
ax.yaxis.grid(True, color=GRID, linewidth=0.8); ax.set_axisbelow(True)
for s in ("top", "right", "left"):
    ax.spines[s].set_visible(False)
ax.spines["bottom"].set_color("#b8b7b0")
ax.tick_params(axis="both", length=0, colors=INK)
ax.set_title("RULER 64K on NVIDIA B200: native drafter vs HiDraft", loc="left", color=INK, fontsize=12.5, pad=24)
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=NATIVE, label="Native drafter"), Patch(color=HIDRAFT, label="With HiDraft")],
          loc="upper right", bbox_to_anchor=(1.0, 1.13), ncol=2, frameon=False, fontsize=10, handlelength=1.2)
fig.tight_layout()
fig.savefig("/ephemeral/hidraft/fig/ruler64k_tau.png", facecolor="white")
