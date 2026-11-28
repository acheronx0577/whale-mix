"""Draw the Whale-Mix sealed-test summary card.

Default output is docs/readme/whalemix-summary.png, next to the root README.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BG = "#0b1220"
PANEL = "#131c2e"
TXT = "#e8edf5"
MUTED = "#8a97ad"
A = "#4cc9f0"
B = "#f4a261"
C = "#9aa5b8"


def main() -> None:
    default_out = Path(__file__).resolve().parents[4] / "docs" / "readme" / "whalemix-summary.png"
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=default_out)
    args = ap.parse_args()
    fig = plt.figure(figsize=(16, 10), dpi=150, facecolor=BG)

    def panel(x, y, w, h, title):
        ax = fig.add_axes([x, y, w, h])
        ax.set_facecolor(PANEL)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_xticks([])
        ax.set_yticks([])
        fig.text(x + 0.012, y + h - 0.035, title, color=TXT, fontsize=15, fontweight="bold")
        return ax

    fig.text(0.03, 0.945, "Whale-Mix", color=TXT, fontsize=28, fontweight="bold")
    fig.text(0.03, 0.91, "Blue whale A-call detector  ·  sealed test: 163 files, 527.6 h, 1,537 calls (exact answer key)", color=MUTED, fontsize=13)

    names = ["Light v1", "MBARI", "Whale-Mix"]
    cols = [C, B, A]
    for i, (metric, vals, fmt, lo, hi, lab) in enumerate([
        ("F1 (same recall)", [75.18, 80.70, 80.54], "{:.2f}%", 70, 82, "higher is better"),
        ("AP", [0.7831, 0.8389, 0.8723], "{:.3f}", 0.75, 0.89, "higher is better"),
        ("False alarms / hour", [0.745, 0.341, 0.354], "{:.3f}", 0, 0.8, "lower is better"),
    ]):
        x = 0.03 + i * 0.315
        panel(x, 0.47, 0.295, 0.39, metric)
        ax2 = fig.add_axes([x + 0.02, 0.5, 0.255, 0.27])
        ax2.set_facecolor(PANEL)
        bars = ax2.bar(names, vals, color=cols, width=0.6)
        ax2.set_ylim(lo, hi)
        for bar, value in zip(bars, vals):
            ax2.text(bar.get_x() + bar.get_width() / 2, value + (hi - lo) * 0.02, fmt.format(value), ha="center", color=TXT, fontsize=12, fontweight="bold")
        for spine in ax2.spines.values():
            spine.set_visible(False)
        ax2.tick_params(colors=TXT, labelsize=11, left=False)
        ax2.set_yticks([])
        fig.text(x + 0.012, 0.805, lab, color=MUTED, fontsize=10)

    panel(0.03, 0.05, 0.295, 0.38, "Whale-Mix · Model")
    rows = [("Architecture", "ConvNeXt + BiGRU"), ("Parameters", "18.27 M"), ("ONNX (fp32)", "70 MB"), ("Checkpoint", "219.5 MB"), ("Input", "52 × 100 spec, 10.16 s"), ("Hop", "5 s"), ("Default threshold", "0.378"), ("At 0.378", "P 86.3%  R 75.5%")]
    for j, (key, value) in enumerate(rows):
        yy = 0.355 - j * 0.036
        fig.text(0.045, yy, key, color=MUTED, fontsize=12)
        fig.text(0.31, yy, value, color=TXT, fontsize=12, ha="right", fontweight="bold")

    panel(0.345, 0.05, 0.295, 0.38, "Whale-Mix · Speed & memory")
    rows = [("CPU · ONNX · 4 thr", "19 ms / window"), ("", "~14 s per audio hour"), ("", "243 MB peak RAM"), ("CPU · PyTorch · 4 thr", "32 ms / window"), ("", "0.5 GB peak RAM"), ("GPU · RTX 5090", "527.6 h in 97 s"), ("", "~19,600× real time")]
    for j, (key, value) in enumerate(rows):
        yy = 0.355 - j * 0.04
        fig.text(0.36, yy, key, color=MUTED, fontsize=12)
        fig.text(0.625, yy, value, color=TXT, fontsize=12, ha="right", fontweight="bold")

    panel(0.66, 0.05, 0.295, 0.38, "Whale-Mix · Training & status")
    rows = [("Data", "1,138 files, 2015–2026"), ("Windows", "17.09 M"), ("Teacher", "MBARI soft scores"), ("Window ROC-AUC", "0.940"), ("Round-1 fine-tune", "80.14% F1 (no gain)"), ("Cross-recorder thr", "0.17 – 0.35 spread"), ("Status", "Final model, ties MBARI"), ("Vast credit", "$5.26")]
    for j, (key, value) in enumerate(rows):
        yy = 0.355 - j * 0.036
        fig.text(0.675, yy, key, color=MUTED, fontsize=12)
        fig.text(0.94, yy, value, color=TXT, fontsize=12, ha="right", fontweight="bold")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, facecolor=BG)
    print(args.out)


if __name__ == "__main__":
    main()
