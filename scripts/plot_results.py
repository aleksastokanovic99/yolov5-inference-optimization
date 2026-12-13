"""Plot benchmark results from results/bench_*.csv into results/*.png (for the README).

Usage (venv active): python scripts/plot_results.py
Reads every results/bench_<variant>.csv that exists (fp32, int8, ...), written by
scripts/run_benchmarks.sh. Rows with batch 1 form the thread sweep; rows with 6 threads
form the batch sweep.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

RESULTS = Path("results")
BATCH_SWEEP_THREADS = 6

# Fixed categorical order: a variant keeps its color in every chart
COLORS = {"fp32": "#257de0", "int8": "#f47230"}
LABELS = {"fp32": "FP32", "int8": "INT8"}
INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.size": 11, "axes.edgecolor": GRID, "axes.labelcolor": INK_2,
    "xtick.color": INK_2, "ytick.color": INK_2, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "legend.frameon": False, "figure.dpi": 120,
})


def load():
    data = {}
    for variant in COLORS:
        path = RESULTS / f"bench_{variant}.csv"
        if path.exists():
            data[variant] = pd.read_csv(path)
    if not data:
        raise SystemExit("No results/bench_*.csv found - run scripts/run_benchmarks.sh first")
    return data


def title(ax, text, sub):
    ax.set_title(text, loc="left", fontsize=13, color=INK, pad=22, fontweight="bold")
    ax.text(0, 1.02, sub, transform=ax.transAxes, fontsize=10, color=INK_2)


def plot_threads(data):
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    # End-of-line labels: the higher line's label goes up, the lower one's down (no overlap)
    ends = {v: df[df.batch == 1].sort_values("threads").drop_duplicates("threads").infer_p50_ms.iloc[-1]
            for v, df in data.items()}
    order = sorted(ends, key=ends.get)
    dy = {v: (i - (len(order) - 1) / 2) * 14 for i, v in enumerate(order)}
    for variant, df in data.items():
        d = df[df.batch == 1].drop_duplicates("threads", keep="first").sort_values("threads")
        c = COLORS[variant]
        ax.fill_between(d.threads, d.infer_p50_ms, d.infer_p95_ms, color=c, alpha=0.12, linewidth=0)
        ax.plot(d.threads, d.infer_p50_ms, color=c, linewidth=2, marker="o", markersize=7,
                markeredgecolor="white", markeredgewidth=2)
        last = d.iloc[-1]
        ax.annotate(f"{LABELS[variant]}  {last.infer_p50_ms:.0f} ms", (last.threads, last.infer_p50_ms),
                    xytext=(8, dy[variant]), textcoords="offset points", va="center", color=INK, fontsize=10)

    # Ideal linear scaling from the FP32 single-thread point
    if "fp32" in data:
        d = data["fp32"][data["fp32"].batch == 1].sort_values("threads")
        t1 = d[d.threads == 1].infer_p50_ms.iloc[0]
        ax.plot(d.threads, t1 / d.threads, color=INK_2, linestyle="--", linewidth=1)
        tl = d.threads.iloc[-1]
        ax.annotate("ideal\nscaling", (tl, t1 / tl), xytext=(8, 0), textcoords="offset points",
                    va="center", color=INK_2, fontsize=9)

    ax.axvline(6, color=GRID, linewidth=1.5, zorder=0)
    ax.text(6.15, ax.get_ylim()[1] * 0.95, "6 physical cores", color=INK_2, fontsize=9, va="top")
    ax.set_xlabel("intra-op threads")
    ax.set_ylabel("inference latency (ms)")
    ax.set_xticks(sorted(next(iter(data.values())).threads.unique()))
    ax.set_ylim(bottom=0)
    ax.set_xlim(right=ax.get_xlim()[1] + 1.8)  # room for end labels
    title(ax, "Inference latency vs. threads", "YOLOv5s 640x640, batch 1 - line = p50, band = p50 to p95")
    fig.tight_layout()
    fig.savefig(RESULTS / "latency_vs_threads.png")
    plt.close(fig)


def plot_batch(data):
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    variants = list(data)
    width = 0.8 / len(variants)
    batches = sorted(next(iter(data.values())).query("threads == @BATCH_SWEEP_THREADS").batch.unique())
    for i, variant in enumerate(variants):
        df = data[variant]
        d = (df[df.threads == BATCH_SWEEP_THREADS].groupby("batch").throughput_img_s.last()
             .reindex(batches))
        xs = [b + (i - (len(variants) - 1) / 2) * width for b in range(len(batches))]
        bars = ax.bar(xs, d.values, width=width - 0.03, color=COLORS[variant], label=LABELS[variant])
        for bar, v in zip(bars, d.values):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.15, f"{v:.1f}", ha="center",
                    fontsize=9, color=INK)
    ax.set_xticks(range(len(batches)))
    ax.set_xticklabels([str(b) for b in batches])
    ax.set_xlabel("batch size")
    ax.set_ylabel("throughput (images / s)")
    ax.grid(axis="x", visible=False)
    if len(variants) > 1:
        ax.legend(loc="upper left", bbox_to_anchor=(0, 1.0), ncol=len(variants))
    ax.set_ylim(0, ax.get_ylim()[1] * 1.15)
    title(ax, "Throughput vs. batch size",
          f"{BATCH_SWEEP_THREADS} threads - on CPU batching does not raise throughput")
    fig.tight_layout()
    fig.savefig(RESULTS / "throughput_vs_batch.png")
    plt.close(fig)


def plot_gemm(peak_core_gflops=59.0, cores=6):
    """Horizontal bars: GFLOPS per GEMM optimization step (results/gemm.csv from gemm_bench)."""
    path = RESULTS / "gemm.csv"
    if not path.exists():
        return False
    df = pd.read_csv(path)
    fig, ax = plt.subplots(figsize=(7.5, 0.55 * len(df) + 1.6))
    ys = list(range(len(df)))[::-1]  # first step on top
    ax.barh(ys, df.gflops, height=0.62, color=COLORS["fp32"])
    for y, (g, sp, th) in zip(ys, zip(df.gflops, df.speedup_vs_naive, df.threads)):
        note = f"{g:.1f}  ({sp:.0f}x)" + (f", {th} threads" if th > 1 else "")
        ax.text(g + df.gflops.max() * 0.01, y, note, va="center", fontsize=9, color=INK)
    ax.set_yticks(ys)
    ax.set_yticklabels(df.variant)
    ax.grid(axis="y", visible=False)
    ax.axvline(peak_core_gflops, color=INK_2, linestyle="--", linewidth=1)
    ax.text(peak_core_gflops, -0.75, " 1-core peak", color=INK_2, fontsize=9, va="center")
    ax.set_ylim(-1.1, len(df) - 0.4)
    ax.set_xlim(0, df.gflops.max() * 1.55)
    ax.set_xlabel("GFLOPS (higher is better)")
    n = int(df.N.iloc[0])
    title(ax, f"SGEMM {n}x{n}: one optimization step at a time",
          f"Ryzen 5 1600X - FP32 peak ~{peak_core_gflops:.0f} GFLOPS/core, ~{peak_core_gflops * cores:.0f} on {cores} cores")
    fig.tight_layout()
    fig.savefig(RESULTS / "gemm_gflops.png")
    plt.close(fig)
    return True


def main():
    data = load()
    plot_threads(data)
    plot_batch(data)
    print("Wrote results/latency_vs_threads.png, results/throughput_vs_batch.png")
    if plot_gemm():
        print("Wrote results/gemm_gflops.png")


if __name__ == "__main__":
    main()
