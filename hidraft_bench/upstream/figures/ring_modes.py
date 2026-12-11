"""Draft KV in SGLang: full-length pool vs ring vs HiDraft options (illustrative)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle

INK, MUTED = "#0b0b0b", "#5f5e5a"
STORED, EMPTY, EDGE = "#d9d8d2", "#ffffff", "#b8b7b0"
NEW, SEL, HOST = "#2a78d6", "#eb6834", "#f3e3c7"
N = 24                       # pages of context, oldest on the left
newest = set(range(N - 4, N))
newest2 = set(range(N - 2, N))
selected = {3, 4, 9, 13, 14, 17}

ALL = "#1baf7a"
rows = [
    ("Full-length draft pool", "full-attention drafters: DSpark, MTP heads", lambda p: STORED, set(range(N)), ALL),
    ("Draft KV ring", "sliding-window DFlash2; default since #56848", lambda p: STORED if p in newest else EMPTY, newest, None),
    ("HiDraft, phase 1 (no offload)", "ring off; the full pool stays on GPU", lambda p: STORED, newest2 | selected, None),
    ("HiDraft with offload", "GPU ring + every page in host memory", lambda p: STORED if p in newest else HOST, newest2 | selected, None),
]

fig, ax = plt.subplots(figsize=(10, 4.3), dpi=200)
ax.set_xlim(-11.5, N + 0.5); ax.set_ylim(len(rows) * 1.25 + 0.3, -0.9); ax.axis("off")
for r, (title, sub, cell, read, read_color) in enumerate(rows):
    y = r * 1.25
    ax.text(-11.3, y + 0.42, title, fontsize=10.5, color=INK, weight="bold", va="center")
    ax.text(-11.3, y + 0.85, sub, fontsize=7.6, color=MUTED, va="center")
    for p in range(N):
        fc = cell(p)
        if p in read:
            if read_color:
                fc = read_color
            else:
                fc = NEW if (p in newest and r < 2) or (p in newest2 and r >= 2) else SEL
        ax.add_patch(Rectangle((p, y), 0.92, 0.8, facecolor=fc, edgecolor=EDGE, linewidth=0.6))
ax.annotate("", xy=(N, -0.45), xytext=(0, -0.45), arrowprops=dict(arrowstyle="->", color=MUTED, lw=1))
ax.text(0, -0.65, "older", fontsize=8, color=MUTED); ax.text(N - 1.6, -0.65, "newest", fontsize=8, color=MUTED)
ax.legend(handles=[Patch(facecolor=STORED, edgecolor=EDGE, label="draft KV on GPU"),
                   Patch(facecolor=HOST, edgecolor=EDGE, label="draft KV in host memory"),
                   Patch(facecolor=EMPTY, edgecolor=EDGE, label="not kept"),
                   Patch(color=ALL, label="read: all"),
                   Patch(color=NEW, label="read: newest"),
                   Patch(color=SEL, label="read: selected far pages")],
          loc="lower center", bbox_to_anchor=(0.5, -0.13), ncol=6, frameon=False, fontsize=8, handlelength=1.1)
fig.tight_layout()
fig.savefig("/ephemeral/hidraft/fig/ring_modes.png", facecolor="white")
