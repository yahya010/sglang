"""Before/after diagram of one SGLang speculative step, for the HiDraft RFC."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

INK, MUTED, SEP = "#0b0b0b", "#5f5e5a", "#e6e5e1"
GREY_F, GREY_E = "#f4f3f0", "#b8b7b0"
BLUE_F, BLUE_E = "#e9f1fb", "#2a78d6"
ORNG_F, ORNG_E = "#fdeee6", "#eb6834"

W, H = 1120, 470
fig = plt.figure(figsize=(W / 100, H / 100), dpi=220)
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(H, 0)
ax.axis("off")
plt.rcParams["font.family"] = "DejaVu Sans"


def box(x, y, w, h, fc, ec, lw=1.2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=8",
                                fc=fc, ec=ec, lw=lw))


def text(x, y, s, size=9, color=INK, weight="normal", family=None, ha="left"):
    ax.text(x, y, s, fontsize=size, color=color, weight=weight, va="baseline", ha=ha,
            family=family or "DejaVu Sans")


def arrow(pts, color=MUTED, lw=1.4):
    for (x0, y0), (x1, y1) in zip(pts[:-2], pts[1:-1]):
        ax.plot([x0, x1], [y0, y1], color=color, lw=lw, solid_capstyle="round")
    ax.add_patch(FancyArrowPatch(pts[-2], pts[-1], arrowstyle="-|>,head_length=7,head_width=4",
                                 color=color, lw=lw, shrinkA=0, shrinkB=0))


# Today
text(24, 34, "SGLang today: one speculative step", 11.5, weight="bold")
box(24, 56, 250, 70, BLUE_F, BLUE_E, 1.4)
text(40, 86, "Target verify", 9.5)
text(40, 106, "CUDA graph, all target layers", 8, MUTED)
arrow([(274, 91), (362, 91)])
text(318, 82, "hidden states", 7.5, MUTED, ha="center")
box(366, 56, 250, 70, GREY_F, GREY_E)
text(382, 86, "Draft model", 9.5)
text(382, 106, "attends to its draft KV", 8, MUTED)
arrow([(616, 91), (700, 91)])
box(704, 46, 392, 92, GREY_F, GREY_E)
text(720, 70, "Draft KV on GPU, one of:", 9.5)
text(720, 92, "• sliding-window ring (DFlash2): newest 2K tokens only,", 8, MUTED)
text(720, 108, "   so far context is never read", 8, MUTED)
text(720, 128, "• full-length pool (DSpark, MTP): grows with context", 8, MUTED)

ax.plot([24, 1096], [168, 168], color=SEP, lw=1.2)

# With HiDraft
text(24, 204, "With --enable-hidraft", 11.5, weight="bold")
box(24, 226, 250, 70, BLUE_F, BLUE_E, 1.4)
text(40, 256, "Target verify", 9.5)
text(40, 276, "unchanged, so outputs are lossless", 8, MUTED)
arrow([(274, 261), (362, 261)])
text(318, 252, "hidden states", 7.5, MUTED, ha="center")
box(366, 226, 250, 70, GREY_F, GREY_E)
text(382, 256, "Draft model", 9.5)
text(382, 276, "same 2K-token read budget", 8, MUTED)
arrow([(616, 261), (700, 261)])
box(704, 216, 392, 92, ORNG_F, ORNG_E, 1.6)
text(720, 242, "Draft reads the newest 512 tokens", 9.5)
text(720, 262, "+ the far pages the target attends to", 9.5)
text(720, 288, "bounded GPU ring + GPU stage for selected pages", 8, MUTED)

arrow([(149, 296), (149, 342)], ORNG_E, 1.6)
box(24, 344, 310, 92, ORNG_F, ORNG_E, 1.6)
text(40, 370, "Score 64-token pages", 9.5)
text(40, 390, "at the target's middle full-attention layer,", 8, MUTED)
text(40, 406, "on a side stream inside the verify graph;", 8, MUTED)
text(40, 422, "the top pages fill the far budget", 8, MUTED)
arrow([(334, 390), (546, 390)], ORNG_E, 1.6)
text(440, 380, "selected pages", 7.5, MUTED, ha="center")
box(550, 344, 330, 92, ORNG_F, ORNG_E, 1.6)
text(566, 370, "Pinned host DRAM holds every draft page", 9.5)
text(566, 390, "(ring drafters: DFlash, DSpark). Selected pages", 8, MUTED)
text(566, 406, "are fetched while verify runs; finished prefixes", 8, MUTED)
text(566, 422, "stay cached for radix-cache hits", 8, MUTED)
arrow([(880, 390), (900, 390), (900, 310)], ORNG_E, 1.6)
text(908, 356, "fetch", 7.5, MUTED)

fig.savefig("/ephemeral/hidraft/fig/before_after.png", facecolor="white")
