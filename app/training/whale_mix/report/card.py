from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BG = "#0b1220"
PANEL = "#131c2e"
TXT = "#e8edf5"
MUTED = "#8a97ad"
A = "#4cc9f0"  # Whale-Mix
B = "#f4a261"  # MBARI
C = "#9aa5b8"  # Light v1

fig = plt.figure(figsize=(16, 10), dpi=150, facecolor=BG)


def panel(x, y, w, h, title):
    ax = fig.add_axes([x, y, w, h])
    ax.set_facecolor(PANEL)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xticks([])
    ax.set_yticks([])
    fig.text(x + 0.012, y + h - 0.035, title, color=TXT, fontsize=15, fontweight="bold")
    return ax


fig.text(0.03, 0.945, "Whale-Mix", color=TXT, fontsize=28, fontweight="bold")
fig.text(
    0.03,
    0.91,
    "Blue whale A-call detector  ·  sealed test: 163 files, 527.6 h, 1,537 calls (exact answer key)",
    color=MUTED,
    fontsize=13,
)

# Accuracy bars
names = ["Light v1", "MBARI", "Whale-Mix"]
cols = [C, B, A]
for i, (metric, vals, fmt, lo, hi, lab) in enumerate(
    [
        ("F1 (same recall)", [75.18, 80.70, 80.54], "{:.2f}%", 70, 82, "higher is better"),
        ("AP", [0.7831, 0.8389, 0.8723], "{:.3f}", 0.75, 0.89, "higher is better"),
        ("False alarms / hour", [0.745, 0.341, 0.354], "{:.3f}", 0, 0.8, "lower is better"),
    ]
):
    x = 0.03 + i * 0.315
    ax = panel(x, 0.47, 0.295, 0.39, metric)
    ax2 = fig.add_axes([x + 0.02, 0.5, 0.255, 0.27])
    ax2.set_facecolor(PANEL)
    bars = ax2.bar(names, vals, color=cols, width=0.6)
    ax2.set_ylim(lo, hi)
    for b, v in zip(bars, vals):
        ax2.text(
            b.get_x() + b.get_width() / 2,
            v + (hi - lo) * 0.02,
            fmt.format(v),
            ha="center",
            color=TXT,
            fontsize=12,
            fontweight="bold",
        )
    for s in ax2.spines.values():
        s.set_visible(False)
    ax2.tick_params(colors=TXT, labelsize=11, left=False)
    ax2.set_yticks([])
    fig.text(x + 0.012, 0.805, lab, color=MUTED, fontsize=10)

# Model panel (Whale-Mix only)
panel(0.03, 0.05, 0.295, 0.38, "Whale-Mix · Model")
rows = [
    ("Architecture", "ConvNeXt + BiGRU"),
    ("Parameters", "18.27 M"),
    ("ONNX (fp32)", "70 MB"),
    ("Checkpoint", "219.5 MB"),
    ("Input", "52 × 100 spec, 10.16 s"),
    ("Hop", "5 s"),
    ("Default threshold", "0.378"),
    ("At 0.378", "P 86.3%  R 75.5%"),
]
for j, (k, v) in enumerate(rows):
    yy = 0.355 - j * 0.036
    fig.text(0.045, yy, k, color=MUTED, fontsize=12)
    fig.text(0.31, yy, v, color=TXT, fontsize=12, ha="right", fontweight="bold")

# Speed & memory comparison
panel(0.345, 0.05, 0.295, 0.38, "Whale-Mix vs MBARI")
# column headers
x_lab, x_wm, x_mb = 0.357, 0.525, 0.627
fig.text(x_wm, 0.355, "Whale-Mix", color=A, fontsize=11, fontweight="bold", ha="right")
fig.text(x_mb, 0.355, "MBARI", color=B, fontsize=11, fontweight="bold", ha="right")

# (section, or None), label, whale-mix value, mbari value
cmp_rows = [
    ("CPU · 4 threads", None, None),
    ("ms / window", "19.0", "28.4"),
    ("infer / audio hour", "14 s", "19 s"),
    ("e2e / audio hour", "21 s", "36 s"),
    ("peak RAM", "243 MB", "1.3 GB"),
    ("GPU · RTX 5090", None, None),
    ("audio scored", "527.6 h", "504 h"),
    ("wall time", "97 s", "571 s"),
    ("real-time factor", "~19,600×", "~3,180×"),
    ("parameters", "18.27 M", "23.59 M"),
    ("on disk", "70 MB", "276 MB"),
]

y0 = 0.330
dy = 0.0235
for j, (lab, wm, mb) in enumerate(cmp_rows):
    yy = y0 - j * dy
    if wm is None:
        fig.text(x_lab, yy, lab, color=MUTED, fontsize=10, fontstyle="italic")
    else:
        fig.text(x_lab, yy, lab, color=MUTED, fontsize=10)
        fig.text(x_wm, yy, wm, color=A, fontsize=10, ha="right", fontweight="bold")
        fig.text(x_mb, yy, mb, color=B, fontsize=10, ha="right", fontweight="bold")

fig.text(
    0.357,
    0.062,
    "CPU: same 1-hour 400 Hz file.  GPU: sealed set vs 2 kHz MARS\nteacher scoring.  MBARI disk size includes unused optimizer slots.",
    color=MUTED,
    fontsize=8,
    linespacing=1.25,
    va="bottom",
)

# Training panel (Whale-Mix only)
panel(0.66, 0.05, 0.295, 0.38, "Whale-Mix · Training & status")
rows = [
    ("Data", "1,138 files, 2015–2026"),
    ("Windows", "17.09 M"),
    ("Teacher", "MBARI soft scores"),
    ("Window ROC-AUC", "0.940"),
    ("Round-1 fine-tune", "80.14% F1 (no gain)"),
    ("Cross-recorder thr", "0.17 – 0.35 spread"),
    ("Status", "Final model, ties MBARI"),
    ("Vast credit", "$5.26"),
]
for j, (k, v) in enumerate(rows):
    yy = 0.355 - j * 0.036
    fig.text(0.675, yy, k, color=MUTED, fontsize=12)
    fig.text(0.94, yy, v, color=TXT, fontsize=12, ha="right", fontweight="bold")

_here = Path(__file__).resolve().parent
_outs = (
    _here / "whalemix-summary.png",
    _here.parents[4] / "docs" / "readme" / "whalemix-summary.png",
)
for _out in _outs:
    _out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(_out, facecolor=BG)
    print("wrote", _out)
