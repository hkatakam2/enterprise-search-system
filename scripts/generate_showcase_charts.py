"""Generate portfolio-grade charts and architecture diagram for the Enterprise Search System showcase."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parent.parent
EVAL_DIR = ROOT / "eval_results"
ASSETS_DIR = ROOT / "docs" / "assets"

# Cohesive slate / indigo / teal / amber palette
BG_LIGHT = "#F8FAFC"
CARD_BG = "#FFFFFF"
TEXT_DARK = "#0F172A"
TEXT_MUTED = "#475569"
GRID_COLOR = "#E2E8F0"
INDIGO = "#4F46E5"
TEAL = "#0D9488"
BLUE = "#2563EB"
AMBER = "#D97706"
EMERALD = "#059669"
ROSE = "#E11D48"
SLATE_BORDER = "#CBD5E1"


def _setup_style() -> None:
    """Configure global Matplotlib typography and crisp figure defaults."""
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "axes.edgecolor": SLATE_BORDER,
            "axes.linewidth": 0.9,
            "axes.facecolor": CARD_BG,
            "figure.facecolor": BG_LIGHT,
            "savefig.facecolor": BG_LIGHT,
            "savefig.dpi": 300,
        }
    )


def _load_json(filename: str) -> dict:
    with (EVAL_DIR / filename).open("r", encoding="utf-8") as f:
        return json.load(f)


def generate_eval_progression() -> None:
    """Chart 05: Multi-slice evaluation progression across Slices 1-5 Dev and Slice 6 Held-Out Test."""
    slices = [
        ("Slice 1\nBaseline", "slice1_baseline.json"),
        ("Slice 2\nSource-Aware", "slice2_source_aware.json"),
        ("Slice 3\nHybrid RRF", "slice3_hybrid.json"),
        ("Slice 4\nBedrock Rerank", "slice4_rerank.json"),
        ("Slice 5\nCitations", "slice5_citations.json"),
        ("Slice 6\nHeld-Out Test", "slice6_heldout_test.json"),
    ]

    labels = [s[0] for s in slices]
    recall, precision, factuality, correctness, cit_validity = [], [], [], [], []
    for _, fname in slices:
        m = _load_json(fname)["summary"]["metrics"]
        recall.append(m["context_recall@5"] * 100)
        precision.append(m["context_precision@5"] * 100)
        factuality.append(m["factuality_rate"] * 100)
        correctness.append(m["correctness_rate"] * 100)
        cv = m.get("citation_validity_rate")
        cit_validity.append(cv * 100 if cv is not None else None)

    x = list(range(len(slices)))
    fig, ax = plt.subplots(figsize=(12.6, 7.0))
    fig.subplots_adjust(top=0.77, bottom=0.14, left=0.07, right=0.97)

    # Shade held-out test zone
    ax.axvspan(4.5, 5.45, color="#ECFDF5", alpha=0.85, zorder=0)
    ax.axvline(4.5, color=EMERALD, linestyle="--", linewidth=1.2, alpha=0.75, zorder=1)
    ax.text(
        4.97,
        111.5,
        "Unseen Held-Out Split (n=50)",
        ha="center",
        va="center",
        fontsize=8.8,
        fontweight="bold",
        color=EMERALD,
        bbox={"boxstyle": "round,pad=0.25", "fc": "#FFFFFF", "ec": EMERALD, "lw": 0.9},
    )

    ax.grid(axis="y", color=GRID_COLOR, linestyle="-", linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)

    series = [
        ("Context Recall@5", recall, INDIGO, "o", "-", 2.6),
        ("Factuality", factuality, EMERALD, "s", "-", 2.6),
        ("Answer Correctness", correctness, AMBER, "^", "-", 2.4),
        ("Context Precision@5", precision, TEAL, "D", "-", 2.4),
    ]

    for name, vals, color, marker, ls, lw in series:
        ax.plot(
            x,
            vals,
            label=name,
            color=color,
            marker=marker,
            linestyle=ls,
            linewidth=lw,
            markersize=7.5,
            zorder=4,
        )

    ax.plot(
        [4, 5],
        [cit_validity[4], cit_validity[5]],
        label="Citation Validity (Slices 5–6)",
        color=ROSE,
        marker="*",
        linestyle="-",
        linewidth=2.4,
        markersize=12,
        zorder=5,
    )

    recall_offsets = [(0, -15), (0, 9), (0, 9), (0, 9), (0, -15), (0, -15)]
    fact_offsets = [(0, 9), (0, -15), (0, -15), (22, -2), (0, 8), (0, 8)]
    corr_offsets = [(0, 9), (0, 9), (0, 9), (0, 9), (0, 9), (0, 9)]
    prec_offsets = [(0, -15), (0, -15), (0, -15), (0, -15), (0, -15), (0, -15)]

    for i in x:
        ax.annotate(
            f"{recall[i]:.1f}%",
            (i, recall[i]),
            textcoords="offset points",
            xytext=recall_offsets[i],
            ha="center",
            fontsize=8.5,
            fontweight="bold",
            color=INDIGO,
        )
        if i < 4:
            ax.annotate(
                f"{factuality[i]:.0f}%",
                (i, factuality[i]),
                textcoords="offset points",
                xytext=fact_offsets[i],
                ha="center",
                fontsize=8.5,
                fontweight="bold",
                color=EMERALD,
            )
        else:
            ax.annotate(
                "100% Factuality\n& Citations",
                (i, 100.0),
                textcoords="offset points",
                xytext=(0, 8),
                ha="center",
                fontsize=8.0,
                fontweight="bold",
                color=EMERALD,
            )
        ax.annotate(
            f"{correctness[i]:.0f}%",
            (i, correctness[i]),
            textcoords="offset points",
            xytext=corr_offsets[i],
            ha="center",
            fontsize=8.5,
            fontweight="bold",
            color=AMBER,
        )
        ax.annotate(
            f"{precision[i]:.1f}%",
            (i, precision[i]),
            textcoords="offset points",
            xytext=prec_offsets[i],
            ha="center",
            fontsize=8.5,
            fontweight="bold",
            color=TEAL,
        )

    ax.annotate(
        "+19.6 pp Recall@5\n(72.3% → 91.8%)",
        xy=(3, recall[3]),
        xytext=(1.35, 99.5),
        fontsize=8.6,
        fontweight="bold",
        color=TEXT_DARK,
        bbox={"boxstyle": "round,pad=0.35", "fc": "#EEF2FF", "ec": INDIGO, "lw": 1},
        arrowprops={"arrowstyle": "->", "color": INDIGO, "lw": 1.2, "connectionstyle": "arc3,rad=-0.12"},
    )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.5, fontweight="bold", color=TEXT_DARK)
    ax.set_ylim(30, 117)
    ax.set_xlim(-0.4, 5.45)
    ax.set_ylabel("Score (%)", fontsize=10.5, fontweight="bold", color=TEXT_DARK)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Legend neatly docked above plot area with zero overlap
    ax.legend(
        loc="lower left",
        bbox_to_anchor=(0.0, 1.015),
        ncol=5,
        frameon=True,
        facecolor=CARD_BG,
        edgecolor=SLATE_BORDER,
        fontsize=8.6,
    )

    fig.suptitle(
        "Enterprise Search System — Eval-Driven Progression (Slices 1–6)",
        x=0.07,
        y=0.955,
        ha="left",
        fontsize=15,
        fontweight="bold",
        color=TEXT_DARK,
    )
    fig.text(
        0.07,
        0.90,
        "Stratified 50-question dev split (Slices 1–5) validated on a 50-question unseen held-out test split (Slice 6, 0.0 pp drop in Factuality, Correctness & Citations)",
        fontsize=9.8,
        color=TEXT_MUTED,
    )

    out_path = ASSETS_DIR / "05_eval_progression.png"
    fig.savefig(out_path)
    plt.close(fig)


def generate_qdrant_hybrid_benchmark() -> None:
    """Chart 06: Retrieval modes (Dense vs Sparse vs Hybrid) and Memory vs Accuracy quantization tuning."""
    data = _load_json("slice3_qdrant_tuning.json")
    modes = data["retrieval_modes"]
    tuning = data["tuning_comparison"]
    ram = data["dense_ram_mb"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 6.2))
    fig.subplots_adjust(top=0.79, bottom=0.17, left=0.06, right=0.92, wspace=0.25)

    # Left panel: Dense vs Sparse vs Hybrid
    mode_labels = ["Dense-only\n(768d)", "Sparse-only\n(BM25 IDF)", "Hybrid\n(RRF Fusion)"]
    recalls = [m["context_recall"] * 100 for m in modes]
    precisions = [m["context_precision"] * 100 for m in modes]
    p95s = [m["search_ms"]["p95"] for m in modes]

    x = list(range(len(mode_labels)))
    w = 0.34
    bars_r = ax1.bar([i - w / 2 for i in x], recalls, width=w, color=INDIGO, label="Context Recall@5", zorder=3)
    bars_p = ax1.bar([i + w / 2 for i in x], precisions, width=w, color=TEAL, label="Context Precision@5", zorder=3)

    for b in bars_r:
        ax1.text(
            b.get_x() + b.get_width() / 2,
            b.get_height() + 1.2,
            f"{b.get_height():.1f}%",
            ha="center",
            va="bottom",
            fontsize=8.8,
            fontweight="bold",
            color=INDIGO,
        )
    for b in bars_p:
        ax1.text(
            b.get_x() + b.get_width() / 2,
            b.get_height() + 1.2,
            f"{b.get_height():.1f}%",
            ha="center",
            va="bottom",
            fontsize=8.8,
            fontweight="bold",
            color=TEAL,
        )

    for i, p95 in enumerate(p95s):
        ax1.text(
            i,
            4.5,
            f"P95: {p95:.2f} ms",
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
            color=TEXT_DARK,
            bbox={"boxstyle": "round,pad=0.25", "fc": "#F1F5F9", "ec": SLATE_BORDER, "lw": 0.8},
            zorder=4,
        )

    ax1.set_title("Retrieval Modes (15,741 Chunks)", fontsize=11.5, fontweight="bold", color=TEXT_DARK, pad=12)
    ax1.set_xticks(x)
    ax1.set_xticklabels(mode_labels, fontsize=9.2, fontweight="bold", color=TEXT_DARK)
    ax1.set_ylabel("Score (%)", fontsize=10, fontweight="bold", color=TEXT_DARK)
    ax1.set_ylim(0, 105)
    ax1.grid(axis="y", color=GRID_COLOR, linewidth=0.8, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper left", frameon=True, facecolor=CARD_BG, edgecolor=SLATE_BORDER, fontsize=8.8)

    # Right panel: Memory vs Hybrid Accuracy across 768d fp32, 256d Matryoshka, 768d int8
    by_label = {item["label"]: item for item in tuning}
    configs = [
        ("768d fp32\n(Default)", ram["768d_fp32"], by_label["Hybrid (RRF)"]["context_recall"] * 100, by_label["Hybrid (RRF)"]["context_precision"] * 100),
        ("256d fp32\n(Matryoshka)", ram["256d_fp32"], by_label["Matryoshka 256d (Hybrid)"]["context_recall"] * 100, by_label["Matryoshka 256d (Hybrid)"]["context_precision"] * 100),
        ("768d int8\n(Scalar Quant)", ram["768d_int8"], by_label["Scalar int8 (Hybrid)"]["context_recall"] * 100, by_label["Scalar int8 (Hybrid)"]["context_precision"] * 100),
    ]

    cx = list(range(len(configs)))
    rams = [c[1] for c in configs]
    c_rec = [c[2] for c in configs]
    c_prec = [c[3] for c in configs]

    ax2_twin = ax2.twinx()
    ram_bars = ax2.bar(cx, rams, width=0.45, color="#CBD5E1", edgecolor="#94A3B8", label="Dense Vector RAM (MB)", zorder=2)
    # Place RAM labels cleanly inside/near base of bars so they never collide with line markers
    for b in ram_bars:
        h = b.get_height()
        y_pos = h * 0.72 if h > 20 else h * 0.42
        ax2.text(
            b.get_x() + b.get_width() / 2,
            y_pos,
            f"{h:.2f} MB",
            ha="center",
            va="center",
            fontsize=8.6,
            fontweight="bold",
            color=TEXT_DARK,
            bbox={"boxstyle": "round,pad=0.2", "fc": "#FFFFFF", "ec": "#94A3B8", "lw": 0.7, "alpha": 0.9},
            zorder=4,
        )

    l1 = ax2_twin.plot(cx, c_rec, color=INDIGO, marker="o", linewidth=2.5, markersize=8, label="Hybrid Recall@5 (%)", zorder=5)
    l2 = ax2_twin.plot(cx, c_prec, color=TEAL, marker="D", linewidth=2.3, markersize=7.5, label="Hybrid Precision@5 (%)", zorder=5)

    for i in cx:
        ax2_twin.annotate(
            f"{c_rec[i]:.1f}%",
            (i, c_rec[i]),
            textcoords="offset points",
            xytext=(0, 9),
            ha="center",
            fontsize=8.5,
            fontweight="bold",
            color=INDIGO,
        )
        ax2_twin.annotate(
            f"{c_prec[i]:.1f}%",
            (i, c_prec[i]),
            textcoords="offset points",
            xytext=(0, 9),
            ha="center",
            fontsize=8.5,
            fontweight="bold",
            color=TEAL,
        )

    ax2_twin.annotate(
        "4× RAM reduction\n(46.12 → 11.53 MB)\nat identical 87.0% recall",
        xy=(2, c_rec[2]),
        xytext=(0.82, 72.5),
        fontsize=8.3,
        fontweight="bold",
        color=TEXT_DARK,
        bbox={"boxstyle": "round,pad=0.3", "fc": "#ECFDF5", "ec": EMERALD, "lw": 1},
        arrowprops={"arrowstyle": "->", "color": EMERALD, "lw": 1.2},
    )

    ax2.set_title("Vector Index Memory vs. Hybrid Accuracy", fontsize=11.5, fontweight="bold", color=TEXT_DARK, pad=12)
    ax2.set_xticks(cx)
    ax2.set_xticklabels([c[0] for c in configs], fontsize=9.2, fontweight="bold", color=TEXT_DARK)
    ax2.set_ylabel("Dense Vector RAM (MB)", fontsize=10, fontweight="bold", color=TEXT_MUTED)
    ax2.set_ylim(0, 68)
    ax2_twin.set_ylabel("Hybrid Score (%)", fontsize=10, fontweight="bold", color=INDIGO, labelpad=10)
    ax2_twin.set_ylim(42, 102)
    ax2.grid(axis="y", color=GRID_COLOR, linewidth=0.8, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2_twin.spines["top"].set_visible(False)

    lines = [ram_bars] + l1 + l2
    lbls = ["Dense RAM (MB)", "Hybrid Recall@5 (%)", "Hybrid Precision@5 (%)"]
    ax2.legend(lines, lbls, loc="upper right", frameon=True, facecolor=CARD_BG, edgecolor=SLATE_BORDER, fontsize=8.3)

    fig.suptitle(
        "Qdrant Hybrid Retrieval & Vector Index Tuning Benchmark",
        x=0.06,
        y=0.95,
        ha="left",
        fontsize=14.8,
        fontweight="bold",
        color=TEXT_DARK,
    )
    fig.text(
        0.06,
        0.89,
        "Measured across 50 dev questions over 15,741 Qdrant points (dense 768d Cosine + sparse BM25 IDF with RRF fusion)",
        fontsize=9.6,
        color=TEXT_MUTED,
    )

    out_path = ASSETS_DIR / "06_qdrant_hybrid_benchmark.png"
    fig.savefig(out_path)
    plt.close(fig)


def generate_latency_and_sources() -> None:
    """Chart 07: Held-out per-stage latency breakdown and per-source recall/factuality."""
    summary = _load_json("slice6_heldout_test.json")["summary"]
    lat = summary["latency_ms"]
    by_src = summary["by_source_type"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 6.5))
    fig.subplots_adjust(top=0.77, bottom=0.18, left=0.13, right=0.97, wspace=0.33)

    stages = [
        ("Citation Verify", lat["verify"]["p50"], lat["verify"]["p95"]),
        ("Qdrant Search", lat["search"]["p50"], lat["search"]["p95"]),
        ("Embed + Retrieve", lat["retrieval"]["p50"], lat["retrieval"]["p95"]),
        ("Bedrock Rerank", lat["rerank"]["p50"], lat["rerank"]["p95"]),
        ("Gemini Generation", lat["generate"]["p50"], lat["generate"]["p95"]),
        ("End-to-End Total", lat["total"]["p50"], lat["total"]["p95"]),
    ]

    y = list(range(len(stages)))
    h = 0.34
    p50_vals = [s[1] for s in stages]
    p95_vals = [s[2] for s in stages]

    b1 = ax1.barh([i + h / 2 for i in y], p50_vals, height=h, color=TEAL, label="P50 Latency (ms)", zorder=3)
    b2 = ax1.barh([i - h / 2 for i in y], p95_vals, height=h, color=INDIGO, label="P95 Latency (ms)", zorder=3)
    ax1.set_xscale("log")
    ax1.set_xlim(0.02, 180000)

    for bar, val in zip(b1, p50_vals):
        txt = f"{val:,.2f} ms" if val < 10 else f"{val:,.1f} ms"
        ax1.text(val * 1.18, bar.get_y() + bar.get_height() / 2, txt, va="center", ha="left", fontsize=8.0, fontweight="bold", color=TEAL)
    for bar, val in zip(b2, p95_vals):
        txt = f"{val:,.2f} ms" if val < 10 else f"{val:,.1f} ms"
        ax1.text(val * 1.18, bar.get_y() + bar.get_height() / 2, txt, va="center", ha="left", fontsize=8.0, fontweight="bold", color=INDIGO)

    ax1.set_yticks(y)
    ax1.set_yticklabels([s[0] for s in stages], fontsize=9.3, fontweight="bold", color=TEXT_DARK)
    ax1.set_xlabel("Latency (ms, log scale)", fontsize=9.8, fontweight="bold", color=TEXT_DARK)
    ax1.set_title("Per-Stage Latency (P50 vs. P95)", fontsize=11.5, fontweight="bold", color=TEXT_DARK, pad=12)
    ax1.grid(axis="x", which="major", color=GRID_COLOR, linewidth=0.8, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.15),
        ncol=2,
        frameon=True,
        facecolor=CARD_BG,
        edgecolor=SLATE_BORDER,
        fontsize=8.8,
    )

    pretty_names = {
        "hubspot": "HubSpot",
        "google_drive": "Google Drive",
        "fireflies": "Fireflies",
        "linear": "Linear",
        "jira": "Jira",
        "github": "GitHub",
        "confluence": "Confluence",
        "gmail": "Gmail",
        "slack": "Slack",
    }
    ordered = sorted(by_src.items(), key=lambda kv: kv[1]["context_recall"])
    src_labels = [f"{pretty_names.get(k, k)} (n={v['count']})" for k, v in ordered]
    src_recalls = [v["context_recall"] * 100 for _, v in ordered]
    src_facts = [v["factuality_rate"] * 100 for _, v in ordered]

    sy = list(range(len(ordered)))
    ax2.barh([i - 0.17 for i in sy], src_recalls, height=0.34, color=BLUE, label="Context Recall@5 (%)", zorder=3)
    ax2.barh([i + 0.17 for i in sy], src_facts, height=0.34, color=EMERALD, alpha=0.88, label="Factuality (%)", zorder=3)

    for i, (rec, fac) in enumerate(zip(src_recalls, src_facts)):
        ax2.text(rec + 1.2, i - 0.17, f"{rec:.1f}%", va="center", ha="left", fontsize=8.0, fontweight="bold", color=BLUE)
        ax2.text(fac + 1.2, i + 0.17, f"{fac:.0f}%", va="center", ha="left", fontsize=8.0, fontweight="bold", color=EMERALD)

    ax2.set_yticks(sy)
    ax2.set_yticklabels(src_labels, fontsize=9.0, fontweight="bold", color=TEXT_DARK)
    ax2.set_xlim(0, 118)
    ax2.set_xlabel("Score (%)", fontsize=9.8, fontweight="bold", color=TEXT_DARK)
    ax2.set_title("Held-Out Performance Across All 9 Sources", fontsize=11.5, fontweight="bold", color=TEXT_DARK, pad=12)
    ax2.grid(axis="x", color=GRID_COLOR, linewidth=0.8, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.15),
        ncol=2,
        frameon=True,
        facecolor=CARD_BG,
        edgecolor=SLATE_BORDER,
        fontsize=8.8,
    )

    fig.suptitle(
        "Held-Out Test Breakdown: Pipeline Latency & Source Coverage (Slice 6, n=50)",
        x=0.05,
        y=0.95,
        ha="left",
        fontsize=14.8,
        fontweight="bold",
        color=TEXT_DARK,
    )
    fig.text(
        0.05,
        0.89,
        "Qdrant search P95 is 33.8 ms & citation verification is 0.11 ms; 100% factuality holds across all 9 enterprise data sources",
        fontsize=9.6,
        color=TEXT_MUTED,
    )

    out_path = ASSETS_DIR / "07_latency_and_sources.png"
    fig.savefig(out_path)
    plt.close(fig)


def _draw_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    subtitle: str,
    fc: str,
    ec: str,
    title_color: str = "#FFFFFF",
    sub_color: str = "#E2E8F0",
    lw: float = 1.6,
) -> None:
    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.012,rounding_size=0.02",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        zorder=4,
    )
    ax.add_patch(box)
    ax.text(
        x + w / 2,
        y + h * 0.65,
        title,
        ha="center",
        va="center",
        fontsize=9.5,
        fontweight="bold",
        color=title_color,
        zorder=5,
    )
    ax.text(
        x + w / 2,
        y + h * 0.30,
        subtitle,
        ha="center",
        va="center",
        fontsize=7.8,
        color=sub_color,
        zorder=5,
    )


def _draw_arrow(
    ax: plt.Axes,
    start: tuple[float, float],
    end: tuple[float, float],
    color: str = "#64748B",
    style: str = "-",
    rad: float = 0.0,
    label: str | None = None,
    label_pos: tuple[float, float] | None = None,
) -> None:
    arr = FancyArrowPatch(
        start,
        end,
        arrowstyle="-|>,head_length=6,head_width=3.8",
        color=color,
        linewidth=1.7,
        linestyle=style,
        connectionstyle=f"arc3,rad={rad}",
        zorder=3,
    )
    ax.add_patch(arr)
    if label and label_pos:
        ax.text(
            label_pos[0],
            label_pos[1],
            label,
            ha="center",
            va="center",
            fontsize=7.6,
            fontweight="bold",
            color=color,
            bbox={"boxstyle": "round,pad=0.2", "fc": "#FFFFFF", "ec": color, "lw": 0.75},
            zorder=6,
        )


def generate_architecture_overview() -> None:
    """Chart 08: Clean visual architecture diagram covering offline indexing, online query, and Phoenix observability."""
    fig, ax = plt.subplots(figsize=(14.0, 7.8))
    fig.subplots_adjust(left=0.02, right=0.98, top=0.87, bottom=0.02)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_facecolor(BG_LIGHT)

    # Section bands
    band_offline = FancyBboxPatch(
        (0.02, 0.68), 0.96, 0.28,
        boxstyle="round,pad=0.01,rounding_size=0.02",
        facecolor="#EEF2FF", edgecolor="#C7D2FE", linewidth=1.2, zorder=1,
    )
    band_online = FancyBboxPatch(
        (0.02, 0.20), 0.96, 0.42,
        boxstyle="round,pad=0.01,rounding_size=0.02",
        facecolor="#F0FDFA", edgecolor="#99F6E4", linewidth=1.2, zorder=1,
    )
    band_obs = FancyBboxPatch(
        (0.02, 0.02), 0.96, 0.13,
        boxstyle="round,pad=0.01,rounding_size=0.02",
        facecolor="#FFFBEB", edgecolor="#FDE68A", linewidth=1.2, zorder=1,
    )
    ax.add_patch(band_offline)
    ax.add_patch(band_online)
    ax.add_patch(band_obs)

    ax.text(0.035, 0.94, "OFFLINE INDEXING PIPELINE  (scripts/ingest.py — Idempotent UUID5 Batch Ingestion)",
            fontsize=9.5, fontweight="bold", color=INDIGO, va="center")
    ax.text(0.035, 0.595, "ONLINE TWO-STAGE RAG & VERIFICATION PIPELINE  (FastAPI POST /query)",
            fontsize=9.5, fontweight="bold", color=TEAL, va="center")
    ax.text(0.035, 0.13, "OBSERVABILITY & HELD-OUT VALIDATION",
            fontsize=9.2, fontweight="bold", color=AMBER, va="center")

    # Offline boxes (y = 0.725, h = 0.16)
    _draw_box(
        ax, 0.04, 0.725, 0.20, 0.16,
        "Enterprise Corpus",
        "9 Sources: Slack, Gmail, Jira,\nConfluence, Drive, GitHub,\nLinear, HubSpot, Fireflies",
        "#1E293B", "#0F172A",
    )
    _draw_box(
        ax, 0.29, 0.725, 0.21, 0.16,
        "Source-Aware Chunking",
        "500 tok, thread/heading aware\n+ [SOURCE | Title | Section]\n(+7.54 pp Recall@5)",
        INDIGO, "#3730A3",
    )
    _draw_box(
        ax, 0.55, 0.725, 0.20, 0.16,
        "Dual Vector Encoding",
        "gemini-embedding-001 (768d)\n+ BM25 IDF Sparse Vectors",
        INDIGO, "#3730A3",
    )
    _draw_box(
        ax, 0.80, 0.725, 0.16, 0.16,
        "Qdrant Hybrid Index",
        "15,741 chunks (:6333)\nDense HNSW + Sparse IDF\nKeyword ACL/Source Filter",
        "#0F172A", "#334155",
    )

    _draw_arrow(ax, (0.245, 0.805), (0.285, 0.805), INDIGO)
    _draw_arrow(ax, (0.505, 0.805), (0.545, 0.805), INDIGO)
    _draw_arrow(ax, (0.755, 0.805), (0.795, 0.805), INDIGO)

    # Online boxes (y = 0.39, h = 0.16)
    _draw_box(
        ax, 0.04, 0.39, 0.13, 0.16,
        "POST /query",
        "Question + optional\nsource_types filter",
        "#1E293B", "#0F172A",
    )
    _draw_box(
        ax, 0.205, 0.39, 0.17, 0.16,
        "Stage 1: Hybrid RRF",
        "Qdrant dense + BM25\nTop 30 candidates\n33.8 ms search P95",
        TEAL, "#115E59",
    )
    _draw_box(
        ax, 0.41, 0.39, 0.17, 0.16,
        "Stage 2: Rerank",
        "AWS Bedrock Cohere\nrerank-v3-5:0 → Top 5\n493.7 ms P95",
        BLUE, "#1D4ED8",
    )
    _draw_box(
        ax, 0.615, 0.39, 0.17, 0.16,
        "Gemini Generation",
        "Structured JSON schema\nwith inline [N] citations\n(gemini-4-hydrogen)",
        INDIGO, "#3730A3",
    )
    _draw_box(
        ax, 0.82, 0.39, 0.145, 0.16,
        "Citation Verifier",
        "Deterministic check\n0.11 ms P95 | 100%\nValidity & Factuality",
        EMERALD, "#047857",
    )

    _draw_arrow(ax, (0.175, 0.47), (0.20, 0.47), TEAL)
    _draw_arrow(ax, (0.38, 0.47), (0.405, 0.47), TEAL)
    _draw_arrow(ax, (0.585, 0.47), (0.61, 0.47), BLUE)
    _draw_arrow(ax, (0.79, 0.47), (0.815, 0.47), INDIGO)

    # Clean arc from Qdrant down into Stage 1 through the open corridor between bands
    _draw_arrow(
        ax,
        (0.88, 0.72),
        (0.29, 0.56),
        color="#475569",
        style="--",
        rad=-0.08,
        label="Hybrid Query + Filter",
        label_pos=(0.62, 0.648),
    )

    # Retry loop curving cleanly DOWNWARD below Gemini Generation & Citation Verifier
    _draw_arrow(
        ax,
        (0.86, 0.385),
        (0.70, 0.385),
        color=ROSE,
        style="-",
        rad=-0.45,
        label="Invalid [N]: max 1 retry → else safe abstention",
        label_pos=(0.78, 0.322),
    )

    # QueryResponse cleanly placed below Stage 1 / Stage 2 (no crossing lines)
    _draw_box(
        ax, 0.23, 0.225, 0.34, 0.08,
        "QueryResponse (HTTP 200)",
        "Answer + Verified [N] Citations + Per-Stage Latency",
        "#FFFFFF", EMERALD, title_color=TEXT_DARK, sub_color=TEXT_MUTED, lw=1.5,
    )
    _draw_arrow(
        ax,
        (0.92, 0.385),
        (0.578, 0.265),
        color=EMERALD,
        rad=-0.20,
        label="Valid / Abstained",
        label_pos=(0.78, 0.250),
    )

    # Observability row
    _draw_box(
        ax, 0.04, 0.032, 0.56, 0.075,
        "Arize Phoenix OpenTelemetry Tracing (:6006)",
        "Nested spans: rag.query → rag.retrieve (EmbedContent) → rag.rerank → rag.generate (GenerateContent) → rag.verify_citations",
        "#FFFFFF", AMBER, title_color=TEXT_DARK, sub_color=TEXT_MUTED, lw=1.4,
    )
    _draw_box(
        ax, 0.64, 0.032, 0.32, 0.075,
        "Held-Out Eval (Slice 6, n=50)",
        "91.8% Recall@5 | 100% Factuality | 80% Correctness | 100% Citations",
        "#FFFFFF", INDIGO, title_color=TEXT_DARK, sub_color=TEXT_MUTED, lw=1.4,
    )
    # Clean OTel arrows from the Online Pipeline band to Phoenix (never crossing labels)
    _draw_arrow(
        ax,
        (0.105, 0.385),
        (0.105, 0.112),
        color=AMBER,
        style=":",
        label="OTel Spans",
        label_pos=(0.105, 0.265),
    )
    _draw_arrow(
        ax,
        (0.60, 0.225),
        (0.56, 0.112),
        color=AMBER,
        style=":",
    )

    fig.suptitle(
        "Enterprise Search System — Production RAG Architecture",
        x=0.025,
        y=0.96,
        ha="left",
        fontsize=15.5,
        fontweight="bold",
        color=TEXT_DARK,
    )
    fig.text(
        0.025,
        0.915,
        "Two-stage hybrid retrieval (Qdrant + Amazon Bedrock Cohere Rerank v3.5), Gemini structured citations, deterministic verification & OpenTelemetry",
        fontsize=9.8,
        color=TEXT_MUTED,
    )

    out_path = ASSETS_DIR / "08_architecture_overview.png"
    fig.savefig(out_path)
    plt.close(fig)


def main() -> None:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    _setup_style()
    generate_eval_progression()
    generate_qdrant_hybrid_benchmark()
    generate_latency_and_sources()
    generate_architecture_overview()
    print("Generated all 4 showcase charts in", ASSETS_DIR)


if __name__ == "__main__":
    main()
