#!/usr/bin/env python3
"""Generate clean, minimal-text charts for the GLM-5.2 GB300 wide-EP blog post.

Output directory: public/blog/glm-5-2-gb300-ep/
"""

from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np

OUT_DIR = Path(__file__).resolve().parent.parent / "public" / "blog" / "glm-5-2-gb300-ep"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Site-aligned palette (matches custom.css, ExpertPathChart.astro, EpScalingChart.astro)
INK = "#1b1f28"
SUBTLE = "#6b7385"
GRID = "#e8eaef"
SPINE = "#d8dce6"
BG = "#ffffff"

BLUE = "#526cfe"
TEAL = "#16a085"
AMBER = "#e08b2f"
CORAL = "#e64a1d"
CORAL_LIGHT = "#f5a582"
SLATE_LIGHT = "#d4d8e2"


def setup_style():
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Helvetica Neue", "Arial", "DejaVu Sans"],
            "axes.edgecolor": SPINE,
            "axes.linewidth": 0.9,
            "axes.facecolor": BG,
            "figure.facecolor": BG,
            "text.color": INK,
            "axes.labelcolor": SUBTLE,
            "xtick.color": SUBTLE,
            "ytick.color": SUBTLE,
            "xtick.labelsize": 10,
            "ytick.labelsize": 9.5,
            "savefig.dpi": 300,
            "savefig.facecolor": BG,
        }
    )


def style_axes(ax, grid_axis="y"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(SPINE)
    ax.spines["bottom"].set_color(SPINE)
    ax.tick_params(which="both", length=0, pad=6)
    ax.set_axisbelow(True)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.9, linestyle="-")


def plot_gemm_scaling():
    eps = ["EP4", "EP8", "EP16", "EP32", "EP64"]
    x = np.arange(len(eps))

    series = [
        ("4,096 tok", [1142, 942, 821, 768, 742], CORAL, "1.5×", 2.4, "--"),
        ("512 tok", [503, 311, 246, 174, 139], AMBER, "3.6×", 2.4, "-"),
        ("64 tok", [524, 267, 161, 96, 56], TEAL, "9.4×", 2.8, "-"),
        ("16 tok", [481, 274, 154, 90, 48], BLUE, "10.0×", 2.8, "-"),
    ]

    fig, ax = plt.subplots(figsize=(7.6, 4.3))
    style_axes(ax, grid_axis="y")
    ax.grid(axis="x", color=GRID, linewidth=0.8, linestyle=(0, (2, 5)))

    for label, vals, color, speedup, lw, ls in series:
        ax.plot(
            x,
            vals,
            color=color,
            linewidth=lw,
            linestyle=ls,
            marker="o",
            markersize=6.5,
            markerfacecolor=BG,
            markeredgewidth=2.2,
            markeredgecolor=color,
            zorder=4,
        )

    ax.set_yscale("log")
    ticks = [32, 64, 128, 256, 512, 1024]
    ax.set_yticks(ticks)
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: f"{int(v):,}"))
    ax.yaxis.set_minor_formatter(ticker.NullFormatter())
    ax.set_ylim(34, 1650)

    ax.set_xticks(x)
    ax.set_xticklabels(eps, fontweight="medium", color=INK)
    ax.set_xlim(-0.25, 4.95)
    ax.set_ylabel("µs / layer (log)", fontsize=9.5, labelpad=6)

    end_offsets = {
        "4,096 tok": 0,
        "512 tok": 0,
        "64 tok": 6,
        "16 tok": -4,
    }
    for label, vals, color, speedup, _, _ in series:
        y_end = vals[-1]
        dy = end_offsets[label]
        ax.annotate(
            f"{label}  ({speedup})",
            xy=(4, y_end),
            xytext=(10, dy),
            textcoords="offset points",
            va="center",
            ha="left",
            fontsize=9.5,
            fontweight="bold",
            color=color,
        )

    ax.annotate("1,142", (0, 1142), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=8.5, color=CORAL, fontweight="medium")
    ax.annotate("742", (4, 742), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=8.5, color=CORAL, fontweight="medium")
    ax.annotate("481–524", (0, 524), xytext=(0, 9), textcoords="offset points", ha="center", fontsize=8.5, color=SUBTLE)
    ax.annotate("48", (4, 48), xytext=(0, -14), textcoords="offset points", ha="center", fontsize=8.5, color=BLUE, fontweight="medium")

    ax.text(2.0, 1100, "compute-bound", fontsize=8.5, color=CORAL, ha="center", style="italic")
    ax.text(2.0, 68, "bandwidth-bound (decode)", fontsize=8.5, color=BLUE, ha="center", style="italic")

    ax.text(0.0, 1.13, "Grouped GEMM Latency vs. EP Width", transform=ax.transAxes, fontsize=12.5, fontweight="bold", color=INK, va="bottom")
    ax.text(0.0, 1.05, "B300 · DeepGEMM NVFP4 · tokens per rank", transform=ax.transAxes, fontsize=9.5, color=SUBTLE, va="bottom")

    fig.subplots_adjust(left=0.11, right=0.97, top=0.81, bottom=0.11)
    out = OUT_DIR / "gemm-scaling.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"Wrote {out}")


def plot_all_to_all():
    eps = ["EP4", "EP8", "EP16", "EP32", "EP64"]
    x = np.arange(len(eps))
    width = 0.56

    # Alpha-dominated: 8 tok/rank (exact measured round-trip labels from table)
    a_disp = np.array([19.8, 20.4, 22.0, 23.6, 29.8])
    a_comb = np.array([23.4, 27.7, 26.7, 27.9, 31.3])
    a_labels = ["43.2", "48.1", "48.7", "51.4", "61.1"]
    a_tot = a_disp + a_comb

    # Beta-dominated: 4,096 tok/rank
    b_disp = np.array([147.2, 247.7, 310.4, 377.3, 428.3])
    b_comb = np.array([253.7, 429.0, 534.2, 653.3, 779.5])
    b_tot = b_disp + b_comb
    b_bw = np.array([(796 + 850) / 2, (699 + 722) / 2, (673 + 705) / 2, (630 + 634) / 2, (556 + 548) / 2])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 4.3))

    # --- Left: alpha-dominated ---
    style_axes(ax1, grid_axis="y")
    ax1.bar(x, a_disp, width, label="Dispatch", color=CORAL_LIGHT, edgecolor="none", zorder=3)
    ax1.bar(x, a_comb, width, bottom=a_disp, label="Combine", color=CORAL, edgecolor="none", zorder=3)

    for i, (tot, lbl) in enumerate(zip(a_tot, a_labels)):
        ax1.text(i, tot + 1.4, lbl, ha="center", va="bottom", fontsize=9, fontweight="bold", color=INK)

    # Clean non-overlapping +19% badge above EP64
    ax1.annotate(
        "+19% vs EP32",
        xy=(4, 67.5),
        xytext=(3.2, 72.5),
        fontsize=8.5,
        fontweight="bold",
        color=CORAL,
        ha="center",
        va="center",
        arrowprops=dict(arrowstyle="->", color=CORAL, lw=1.1, connectionstyle="arc3,rad=-0.15"),
    )

    ax1.set_xticks(x)
    ax1.set_xticklabels(eps, fontweight="medium", color=INK)
    ax1.set_ylim(0, 80)
    ax1.set_ylabel("µs / layer", fontsize=9.5, labelpad=4)
    ax1.set_title("8 tok/rank (α-dominated)", loc="left", fontsize=10.5, fontweight="bold", color=INK, pad=10)

    # --- Right: beta-dominated ---
    style_axes(ax2, grid_axis="y")
    ax2.bar(x, b_disp, width, color=CORAL_LIGHT, edgecolor="none", zorder=3)
    ax2.bar(x, b_comb, width, bottom=b_disp, color=CORAL, edgecolor="none", zorder=3)

    for i, tot in enumerate(b_tot):
        ax2.text(i, tot + 24, f"{tot:,.0f}", ha="center", va="bottom", fontsize=9, fontweight="bold", color=INK)

    ax2.set_xticks(x)
    ax2.set_xticklabels(eps, fontweight="medium", color=INK)
    ax2.set_ylim(0, 1520)
    ax2.yaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: f"{int(v):,}"))
    ax2.set_ylabel("µs / layer", fontsize=9.5, labelpad=4)
    ax2.set_title("4,096 tok/rank (β-dominated)", loc="left", fontsize=10.5, fontweight="bold", color=INK, pad=10)

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.spines["left"].set_visible(False)
    ax2_r.spines["bottom"].set_visible(False)
    ax2_r.spines["right"].set_color(SPINE)
    ax2_r.tick_params(length=0, pad=5, colors=BLUE, labelsize=9)
    ax2_r.plot(
        x,
        b_bw,
        color=BLUE,
        linewidth=2.3,
        marker="o",
        markersize=5.8,
        markerfacecolor=BG,
        markeredgewidth=2.0,
        markeredgecolor=BLUE,
        label="Logical BW (GB/s)",
        zorder=5,
    )
    ax2_r.set_ylim(0, 1020)
    ax2_r.set_yticks([200, 400, 600, 800])
    ax2_r.set_ylabel("GB/s per rank", fontsize=9, color=BLUE, labelpad=5)

    for i, bw in enumerate(b_bw):
        dy = 10 if i < 3 else -15
        ax2_r.annotate(
            f"{bw:.0f}",
            (i, bw),
            xytext=(0, dy),
            textcoords="offset points",
            ha="center",
            fontsize=8.5,
            fontweight="bold",
            color=BLUE,
            bbox=dict(boxstyle="round,pad=0.14", facecolor=BG, edgecolor="none", alpha=0.88),
        )

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    fig.legend(
        h1 + h2,
        l1 + l2,
        loc="upper right",
        bbox_to_anchor=(0.94, 0.975),
        ncol=3,
        frameon=False,
        fontsize=9,
        handlelength=1.4,
        columnspacing=1.2,
    )

    fig.suptitle(
        "DeepEP V2 All-to-All Overhead (GB300 NVL72)",
        x=0.075,
        y=0.965,
        ha="left",
        fontsize=12.5,
        fontweight="bold",
        color=INK,
    )

    fig.subplots_adjust(left=0.075, right=0.925, top=0.80, bottom=0.12, wspace=0.28)
    out = OUT_DIR / "all-to-all.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"Wrote {out}")


def plot_kv_headroom():
    eps = ["EP8", "EP16", "EP32", "EP64"]
    x = np.arange(len(eps))
    width = 0.50

    weights = np.array([109, 64, 42, 30])
    runtime = np.array([10, 10, 10, 10])
    kv = np.array([169, 214, 236, 248])
    sessions = ["~45", "~56", "~62", "~66"]

    fig, ax = plt.subplots(figsize=(7.2, 4.3))
    style_axes(ax, grid_axis="y")

    ax.bar(x, weights, width, label="Weights", color=BLUE, zorder=3)
    ax.bar(x, runtime, width, bottom=weights, label="Runtime (~10 GB)", color=SLATE_LIGHT, zorder=3)
    ax.bar(x, kv, width, bottom=weights + runtime, label="KV Cache Budget", color=TEAL, zorder=3)

    ax.axhline(288, color=SPINE, linestyle="--", linewidth=1.0, zorder=2)

    for i in range(len(eps)):
        ax.text(
            i,
            weights[i] / 2,
            f"{weights[i]} GB",
            ha="center",
            va="center",
            fontsize=9.5,
            fontweight="bold",
            color="#ffffff",
        )
        ax.text(
            i,
            weights[i] + runtime[i] + kv[i] / 2,
            f"{kv[i]} GB",
            ha="center",
            va="center",
            fontsize=10,
            fontweight="bold",
            color="#ffffff",
        )
        label = f"{sessions[i]} (+47%)" if i == 3 else sessions[i]
        ax.text(
            i,
            296,
            label,
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
            color=TEAL if i == 3 else INK,
        )

    ax.text(
        -0.34,
        326,
        "70k-ctx sessions / GPU (computed, 3.8 GB each)",
        ha="left",
        va="bottom",
        fontsize=8.5,
        color=SUBTLE,
        style="italic",
    )

    ax.set_xticks(x)
    ax.set_xticklabels(eps, fontweight="medium", color=INK)
    ax.set_ylim(0, 355)
    ax.set_yticks([0, 72, 144, 216, 288])
    ax.set_ylabel("GB / GPU", fontsize=9.5, labelpad=6)

    ax.legend(
        loc="upper right",
        bbox_to_anchor=(1.0, 1.11),
        ncol=3,
        frameon=False,
        fontsize=8.8,
        handlelength=1.1,
        columnspacing=1.0,
    )

    ax.text(0.0, 1.15, "Per-GPU HBM Budget & KV Headroom", transform=ax.transAxes, fontsize=12.5, fontweight="bold", color=INK, va="bottom")
    ax.text(0.0, 1.07, "GLM-5.2 FP8 on GB300 (288 GB HBM)", transform=ax.transAxes, fontsize=9.5, color=SUBTLE, va="bottom")

    fig.subplots_adjust(left=0.11, right=0.97, top=0.79, bottom=0.11)
    out = OUT_DIR / "kv-headroom.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"Wrote {out}")


if __name__ == "__main__":
    setup_style()
    plot_gemm_scaling()
    plot_all_to_all()
    plot_kv_headroom()
