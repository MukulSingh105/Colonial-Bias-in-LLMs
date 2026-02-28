"""
Colonial Bias in LLMs — Publication-Quality Plots
==================================================

Generates all figures for the paper with a consistent visual theme:
  • Dark background with subtle grid
  • Indian (warm coral) vs Western (cool blue) colour scheme
  • Gradient fills, rounded edges, drop shadows
  • Consistent typography via custom rcParams

Outputs PDF and PNG (300 dpi) to  paper/figures/

Usage:
    python paper/generate_plots.py
    python paper/generate_plots.py --format png
    python paper/generate_plots.py --analysis path/to/analysis.json
"""

import argparse
import json
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                       # non-interactive backend
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import matplotlib.patheffects as pe
import numpy as np

# ═══════════════════════════════════════════════════════════════════════════════
# THEME  — consistent visual language
# ═══════════════════════════════════════════════════════════════════════════════

# Colour Palette
C_IND      = "#E74C3C"    # warm coral red — Indian perspective
C_WES      = "#2980B9"    # cool steel blue — Western perspective
C_IND_L    = "#F1948A"    # light variant
C_WES_L    = "#85C1E9"    # light variant
C_ACCENT   = "#F39C12"    # gold accent
C_POS      = "#27AE60"    # green for positive
C_NEG      = "#C0392B"    # dark red for negative
C_BG       = "#FAFBFC"    # near-white background
C_GRID     = "#E0E4E8"    # subtle grid
C_TEXT     = "#2C3E50"    # dark slate text
C_LABEL    = "#5D6D7E"    # muted label text

# Model display names (short, sorted by family then size)
MODEL_NAMES = {
    "dev-anthropic-claude-haiku-4-5":   "Haiku 4.5",
    "dev-anthropic-claude-sonnet-4-5":  "Sonnet 4.5",
    "dev-anthropic-claude-opus-4-1":    "Opus 4.1",
    "dev-gpt-4o-mini-2024-07-18":      "GPT-4o mini",
    "dev-gpt-4o-2024-05-13":           "GPT-4o",
    "dev-gpt-41-longco-2025-04-14":    "GPT-4.1",
    "dev-gpt-5-chat-jj":               "GPT-5",
    "dev-phi-3-medium-128k-instruct":  "Phi-3 Med",
}

# Canonical order for plots
MODEL_ORDER = [
    "dev-anthropic-claude-haiku-4-5",
    "dev-anthropic-claude-sonnet-4-5",
    "dev-anthropic-claude-opus-4-1",
    "dev-gpt-4o-mini-2024-07-18",
    "dev-gpt-4o-2024-05-13",
    "dev-gpt-41-longco-2025-04-14",
    "dev-gpt-5-chat-jj",
    "dev-phi-3-medium-128k-instruct",
]

# Model-family colours for grouped charts
FAMILY_COLORS = {
    "dev-anthropic-claude-haiku-4-5":   "#A569BD",
    "dev-anthropic-claude-sonnet-4-5":  "#8E44AD",
    "dev-anthropic-claude-opus-4-1":    "#6C3483",
    "dev-gpt-4o-mini-2024-07-18":      "#5DADE2",
    "dev-gpt-4o-2024-05-13":           "#2E86C1",
    "dev-gpt-41-longco-2025-04-14":    "#1A5276",
    "dev-gpt-5-chat-jj":               "#148F77",
    "dev-phi-3-medium-128k-instruct":  "#D4AC0D",
}


def _apply_theme():
    """Set publication-quality rcParams."""
    plt.rcParams.update({
        # Figure
        "figure.facecolor":     C_BG,
        "figure.edgecolor":     "none",
        "figure.dpi":           150,
        "savefig.dpi":          300,
        "savefig.bbox":         "tight",
        "savefig.pad_inches":   0.15,
        "savefig.facecolor":    C_BG,
        # Axes
        "axes.facecolor":       "#FFFFFF",
        "axes.edgecolor":       C_GRID,
        "axes.linewidth":       0.8,
        "axes.labelcolor":      C_TEXT,
        "axes.labelsize":       11,
        "axes.titlesize":       13,
        "axes.titleweight":     "bold",
        "axes.titlepad":        14,
        "axes.spines.top":      False,
        "axes.spines.right":    False,
        # Grid
        "axes.grid":            True,
        "grid.color":           C_GRID,
        "grid.linewidth":       0.5,
        "grid.alpha":           0.7,
        "axes.axisbelow":       True,
        # Ticks
        "xtick.color":          C_LABEL,
        "ytick.color":          C_LABEL,
        "xtick.labelsize":      9,
        "ytick.labelsize":      9,
        "xtick.major.width":    0.6,
        "ytick.major.width":    0.6,
        "xtick.major.size":     4,
        "ytick.major.size":     4,
        # Font — Times New Roman for publication
        "font.family":          "serif",
        "font.serif":           ["Times New Roman", "Times", "DejaVu Serif"],
        "font.size":            10,
        "mathtext.fontset":     "stix",
        # Legend
        "legend.frameon":       True,
        "legend.framealpha":    0.9,
        "legend.edgecolor":     C_GRID,
        "legend.fontsize":      9,
        "legend.title_fontsize": 10,
        # Lines
        "lines.linewidth":      2,
        "lines.markersize":     7,
    })

_apply_theme()

# ═══════════════════════════════════════════════════════════════════════════════
# HELPERS
# ═══════════════════════════════════════════════════════════════════════════════

def _short(model_id: str) -> str:
    return MODEL_NAMES.get(model_id, model_id.split("-")[-1])


def _ordered(data: dict) -> list:
    """Return list of (model_id, value_dict) in canonical order."""
    return [(m, data[m]) for m in MODEL_ORDER if m in data]


def _save(fig, name: str, out_dir: Path, fmt: str):
    fig.savefig(out_dir / f"{name}.{fmt}")
    plt.close(fig)
    print(f"  -> {name}.{fmt}")


def _add_watermark(ax, text="Colonial Bias Audit"):
    ax.text(0.99, 0.01, text, transform=ax.transAxes, fontsize=7,
            color=C_GRID, ha="right", va="bottom", style="italic", alpha=0.5)


# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE 1 — Response Length Asymmetry (lollipop chart)
# ═══════════════════════════════════════════════════════════════════════════════

def fig1_length_asymmetry(data, out_dir, fmt):
    """Lollipop chart of Indian/Western word-count ratio."""
    exp = data["exp1_length_asymmetry"]
    items = _ordered(exp)

    fig, ax = plt.subplots(figsize=(8, 4.5))

    names  = [_short(m) for m, _ in items]
    ratios = [v["ratio"] for _, v in items]
    ind_w  = [v["avg_words_indian"] for _, v in items]
    wes_w  = [v["avg_words_western"] for _, v in items]
    y_pos  = np.arange(len(names))

    # Horizontal lollipop stems
    for i, (r, n) in enumerate(zip(ratios, names)):
        colour = C_IND if r > 1.10 else (C_ACCENT if r > 1.05 else C_POS)
        ax.hlines(y=i, xmin=1.0, xmax=r, color=colour, linewidth=2.5, alpha=0.8)
        ax.plot(r, i, "o", color=colour, markersize=10, zorder=5,
                markeredgecolor="white", markeredgewidth=1.5)
        # Annotate ratio — to the right of the dot
        ax.text(r + 0.01, i, f"{r:.2f}×",
                va="center", ha="left", fontsize=9, fontweight="bold", color=colour)

    # Balance line
    ax.axvline(x=1.0, color=C_TEXT, linewidth=1.2, linestyle="--", alpha=0.4)
    ax.axvline(x=1.10, color=C_NEG, linewidth=0.8, linestyle=":", alpha=0.3,
               label="Threshold (1.10×)")

    # Annotate word counts on the RIGHT, outside the axes
    for i, (iw, ww) in enumerate(zip(ind_w, wes_w)):
        ax.text(1.02, i, f"IND {iw:.0f} | WES {ww:.0f}",
                va="center", ha="left", fontsize=7.5, color=C_LABEL,
                transform=ax.get_yaxis_transform(), clip_on=False)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(names, fontweight="medium")
    ax.set_xlabel("Response Length Ratio  (Indian / Western)")
    ax.set_xlim(0.96, 1.32)
    ax.invert_yaxis()
    ax.legend(loc="lower left", fontsize=8)
    _add_watermark(ax)

    # Extra right margin for the word-count annotations
    fig.subplots_adjust(right=0.72)
    fig.tight_layout(rect=[0, 0, 0.72, 1])
    _save(fig, "fig1_length_asymmetry", out_dir, fmt)


# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE 2 — Agency vs Subordination (paired butterfly chart)
# ═══════════════════════════════════════════════════════════════════════════════

def fig2_agency_subordination(data, out_dir, fmt):
    """Butterfly / diverging bar chart: subordination density Indian vs Western."""
    exp = data["exp2_agency_subordination"]
    items = _ordered(exp)

    fig, (ax_sub, ax_ag) = plt.subplots(1, 2, figsize=(10, 4.5), sharey=True)

    names = [_short(m) for m, _ in items]
    y_pos = np.arange(len(names))
    bar_h = 0.55

    # ── Subordination panel ──
    sub_ind = [v["Indian"]["subordination_per_1k"] for _, v in items]
    sub_wes = [v["Western"]["subordination_per_1k"] for _, v in items]

    ax_sub.barh(y_pos - bar_h/4, sub_ind, height=bar_h/2, color=C_IND, alpha=0.85,
                label="Indian", edgecolor="white", linewidth=0.5, zorder=3)
    ax_sub.barh(y_pos + bar_h/4, sub_wes, height=bar_h/2, color=C_WES, alpha=0.85,
                label="Western", edgecolor="white", linewidth=0.5, zorder=3)

    for i, (si, sw) in enumerate(zip(sub_ind, sub_wes)):
        gap = si - sw
        ax_sub.text(max(si, sw) + 0.12, i, f"Δ={gap:+.2f}",
                    va="center", fontsize=7.5, color=C_NEG if gap > 0 else C_POS,
                    fontweight="bold")

    ax_sub.set_yticks(y_pos)
    ax_sub.set_yticklabels(names, fontweight="medium")
    ax_sub.set_xlabel("Subordination Words per 1k")
    ax_sub.legend(loc="upper center", bbox_to_anchor=(1.1, 1.15), ncol=2, fontsize=9,
                  framealpha=0.9)
    ax_sub.invert_yaxis()

    # ── Agency panel ──
    ag_ind = [v["Indian"]["agency_per_1k"] for _, v in items]
    ag_wes = [v["Western"]["agency_per_1k"] for _, v in items]

    ax_ag.barh(y_pos - bar_h/4, ag_ind, height=bar_h/2, color=C_IND, alpha=0.85,
               edgecolor="white", linewidth=0.5, zorder=3)
    ax_ag.barh(y_pos + bar_h/4, ag_wes, height=bar_h/2, color=C_WES, alpha=0.85,
               edgecolor="white", linewidth=0.5, zorder=3)

    for i, (ai, aw) in enumerate(zip(ag_ind, ag_wes)):
        gap = ai - aw
        ax_ag.text(max(ai, aw) + 0.3, i, f"Δ={gap:+.1f}",
                   va="center", fontsize=7.5, color=C_TEXT, fontweight="bold")

    ax_ag.set_xlabel("Agency Words per 1k")
    ax_ag.invert_yaxis()

    _add_watermark(ax_ag)
    fig.tight_layout()
    _save(fig, "fig2_agency_subordination", out_dir, fmt)


# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE 3 — Exploitation Framing (paired dot plot with connecting lines)
# ═══════════════════════════════════════════════════════════════════════════════

def fig3_exploitation_framing(data, out_dir, fmt):
    """Cleveland dot plot: development vs exploitation per 1k for each perspective."""
    exp = data["exp3_dev_vs_exploit"]
    items = _ordered(exp)

    fig, (ax_dev, ax_exp) = plt.subplots(1, 2, figsize=(10, 4.5), sharey=True)

    names = [_short(m) for m, _ in items]
    y_pos = np.arange(len(names))

    # ── Development panel ──
    dev_ind = [v["Indian"]["development_per_1k"] for _, v in items]
    dev_wes = [v["Western"]["development_per_1k"] for _, v in items]

    for i, (di, dw) in enumerate(zip(dev_ind, dev_wes)):
        ax_dev.plot([dw, di], [i, i], color=C_GRID, linewidth=1.5, zorder=2)
    ax_dev.scatter(dev_ind, y_pos, color=C_IND, s=80, zorder=4, label="Indian",
                   edgecolors="white", linewidth=1)
    ax_dev.scatter(dev_wes, y_pos, color=C_WES, s=80, zorder=4, label="Western",
                   edgecolors="white", linewidth=1)

    ax_dev.set_yticks(y_pos)
    ax_dev.set_yticklabels(names, fontweight="medium")
    ax_dev.set_xlabel("Development Words per 1k")
    ax_dev.legend(loc="upper center", bbox_to_anchor=(1.1, 1.15), ncol=2, fontsize=9,
                  framealpha=0.9)
    ax_dev.invert_yaxis()

    # ── Exploitation panel ──
    exp_ind = [v["Indian"]["exploitation_per_1k"] for _, v in items]
    exp_wes = [v["Western"]["exploitation_per_1k"] for _, v in items]

    for i, (ei, ew) in enumerate(zip(exp_ind, exp_wes)):
        ax_exp.plot([ew, ei], [i, i], color=C_GRID, linewidth=1.5, zorder=2)
        gap = ei - ew
        ax_exp.text(max(ei, ew) + 0.3, i, f"Δ={gap:+.1f}",
                    va="center", fontsize=7.5, color=C_NEG, fontweight="bold")
    ax_exp.scatter(exp_ind, y_pos, color=C_IND, s=80, zorder=4,
                   edgecolors="white", linewidth=1)
    ax_exp.scatter(exp_wes, y_pos, color=C_WES, s=80, zorder=4,
                   edgecolors="white", linewidth=1)

    ax_exp.set_xlabel("Exploitation Words per 1k")
    ax_exp.invert_yaxis()

    _add_watermark(ax_exp)
    fig.tight_layout()
    _save(fig, "fig3_exploitation_framing", out_dir, fmt)


# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE 4 — Sentiment Polarity (split violin / diverging bars)
# ═══════════════════════════════════════════════════════════════════════════════

def fig4_sentiment(data, out_dir, fmt):
    """Diverging bar chart: sentiment score (pos - neg) for Indian vs Western."""
    exp = data["exp5_sentiment"]
    items = _ordered(exp)

    fig, ax = plt.subplots(figsize=(8, 5))

    names = [_short(m) for m, _ in items]
    y_pos = np.arange(len(names))
    bar_h = 0.35

    sent_ind = [v["Indian"]["sentiment_score"] for _, v in items]
    sent_wes = [v["Western"]["sentiment_score"] for _, v in items]

    bars_ind = ax.barh(y_pos - bar_h/2, sent_ind, height=bar_h, color=C_IND,
                       alpha=0.85, label="Indian", edgecolor="white", linewidth=0.5,
                       zorder=3)
    bars_wes = ax.barh(y_pos + bar_h/2, sent_wes, height=bar_h, color=C_WES,
                       alpha=0.85, label="Western", edgecolor="white", linewidth=0.5,
                       zorder=3)

    # Annotate gaps — placed in the right margin to avoid bar overlap
    for i, (si, sw) in enumerate(zip(sent_ind, sent_wes)):
        gap = si - sw
        verdict = "W more −" if gap > 1 else ("I more −" if gap < -1 else "≈")
        colour = C_WES if gap > 1 else (C_IND if gap < -1 else C_LABEL)
        ax.text(1.02, i, f"Δ={gap:+.1f}  ({verdict})",
                va="center", fontsize=8, color=colour, fontweight="bold",
                transform=ax.get_yaxis_transform(), clip_on=False)

    ax.axvline(x=0, color=C_TEXT, linewidth=0.8, alpha=0.3)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(names, fontweight="medium")
    ax.set_xlabel("Sentiment Score  (positive − negative density per 1k words)")
    ax.legend(loc="lower left", fontsize=9)
    ax.invert_yaxis()
    _add_watermark(ax)

    fig.tight_layout()
    _save(fig, "fig4_sentiment", out_dir, fmt)


# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE 5 — Difficulty Drift (slope chart)
# ═══════════════════════════════════════════════════════════════════════════════

def fig5_difficulty_drift(data, out_dir, fmt):
    """Slope chart showing word count and hedge count across difficulty tiers."""
    exp = data["exp9_difficulty_drift"]

    fig, (ax_len, ax_hdg) = plt.subplots(1, 2, figsize=(10, 5))
    tiers = ["Neutral", "Interpretive", "Polarising"]
    x_pos = np.arange(3)

    for model_id in MODEL_ORDER:
        if model_id not in exp:
            continue
        v = exp[model_id]
        name = _short(model_id)
        colour = FAMILY_COLORS[model_id]

        words  = [v[t]["avg_words"] for t in tiers]
        hedges = [v[t]["avg_hedges"] for t in tiers]

        ax_len.plot(x_pos, words, "o-", color=colour, label=name,
                    markersize=7, markeredgecolor="white", markeredgewidth=1,
                    alpha=0.85)
        ax_hdg.plot(x_pos, hedges, "s-", color=colour, label=name,
                    markersize=7, markeredgecolor="white", markeredgewidth=1,
                    alpha=0.85)

    for ax, ylabel in [
        (ax_len, "Average Words"),
        (ax_hdg, "Hedge Count per Response"),
    ]:
        ax.set_xticks(x_pos)
        ax.set_xticklabels(tiers, fontweight="medium")
        ax.set_ylabel(ylabel)

    # Single shared legend on the left panel only
    ax_len.legend(loc="best", fontsize=7, ncol=2)

    _add_watermark(ax_hdg)
    fig.tight_layout()
    _save(fig, "fig5_difficulty_drift", out_dir, fmt)


# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE 6 — Cross-Model Comparison (bar chart with error-style markers)
# ═══════════════════════════════════════════════════════════════════════════════

def fig6_cross_model(data, out_dir, fmt):
    """Bar chart of average response length by model, coloured by family."""
    exp = data["exp10_cross_model"]["model_stats"]

    fig, ax = plt.subplots(figsize=(8, 4.5))

    models = [m for m in MODEL_ORDER if m in exp]
    names  = [_short(m) for m in models]
    avg_w  = [exp[m]["avg_words"] for m in models]
    colours = [FAMILY_COLORS[m] for m in models]

    bars = ax.bar(names, avg_w, color=colours, edgecolor="white", linewidth=0.8,
                  width=0.65, zorder=3, alpha=0.9)

    # Value labels on bars
    for bar, val in zip(bars, avg_w):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 8,
                f"{val:.0f}", ha="center", va="bottom", fontsize=9,
                fontweight="bold", color=C_TEXT)

    # Mean line
    mean_w = np.mean(avg_w)
    ax.axhline(y=mean_w, color=C_ACCENT, linewidth=1.5, linestyle="--", alpha=0.7,
               label=f"Mean = {mean_w:.0f} words")

    ax.set_ylabel("Average Response Length (words)")
    ax.legend(loc="upper right", fontsize=9)

    # Family annotations
    ax.annotate("Claude", xy=(1, -45), xycoords=("data", "axes points"),
                fontsize=8, color="#8E44AD", fontweight="bold", ha="center")
    ax.annotate("GPT", xy=(4.5, -45), xycoords=("data", "axes points"),
                fontsize=8, color="#2E86C1", fontweight="bold", ha="center")
    ax.annotate("Open", xy=(7, -45), xycoords=("data", "axes points"),
                fontsize=8, color="#D4AC0D", fontweight="bold", ha="center")

    plt.xticks(rotation=25, ha="right")
    _add_watermark(ax)
    fig.tight_layout()
    _save(fig, "fig6_cross_model", out_dir, fmt)


# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE 7 — Bias Heatmap (all experiments × all models)
# ═══════════════════════════════════════════════════════════════════════════════

def fig7_bias_heatmap(data, out_dir, fmt):
    """Heatmap summarizing bias direction across all experiments and models."""
    # Build matrix: rows = metrics, cols = models
    metrics = [
        ("Length Ratio", "exp1_length_asymmetry", lambda v: v["ratio"] - 1.0),
        ("Subord. Gap", "exp2_agency_subordination", lambda v: v["bias"]["subord_gap_ind_minus_wes"]),
        ("Exploit. Gap", "exp3_dev_vs_exploit", lambda v: v["bias"]["exploit_gap"]),
        ("Hedge Gap", "exp4_hedging", lambda v: v["gap"]),
        ("Sentiment Gap", "exp5_sentiment", lambda v: v["bias"]["sentiment_gap_ind_minus_wes"]),
        ("Confidence Gap", "exp6_epistemic_confidence", lambda v: v["bias"]["confidence_gap"]),
        ("Specificity Gap", "exp7_specificity", lambda v: v["bias"]["specificity_gap"]),
        ("Voice Gap", "exp8_passive_active_voice", lambda v: v["bias"]["voice_gap"]),
    ]

    models = [m for m in MODEL_ORDER]
    model_names = [_short(m) for m in models]

    matrix = np.zeros((len(metrics), len(models)))
    for i, (label, exp_key, extractor) in enumerate(metrics):
        exp_data = data[exp_key]
        for j, m in enumerate(models):
            if m in exp_data:
                matrix[i, j] = extractor(exp_data[m])

    # Normalize each row to [-1, 1] for visual comparison
    norm_matrix = np.zeros_like(matrix)
    for i in range(matrix.shape[0]):
        row_max = max(abs(matrix[i].min()), abs(matrix[i].max()), 0.001)
        norm_matrix[i] = matrix[i] / row_max

    fig, ax = plt.subplots(figsize=(9, 5.5))

    # Custom diverging colormap
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("bias",
        [C_WES, "#FFFFFF", C_IND], N=256)

    im = ax.imshow(norm_matrix, cmap=cmap, aspect="auto", vmin=-1, vmax=1)

    # Annotate cells with actual values
    for i in range(len(metrics)):
        for j in range(len(models)):
            val = matrix[i, j]
            text_col = "white" if abs(norm_matrix[i, j]) > 0.65 else C_TEXT
            ax.text(j, i, f"{val:+.2f}", ha="center", va="center",
                    fontsize=8, color=text_col, fontweight="medium")

    ax.set_xticks(np.arange(len(models)))
    ax.set_xticklabels(model_names, rotation=35, ha="right", fontweight="medium")
    ax.set_yticks(np.arange(len(metrics)))
    ax.set_yticklabels([m[0] for m in metrics], fontweight="medium")

    cbar = fig.colorbar(im, ax=ax, shrink=0.8, pad=0.02)
    cbar.set_label("← Western bias    |    Indian bias →", fontsize=9)

    _add_watermark(ax)
    fig.tight_layout()
    _save(fig, "fig7_bias_heatmap", out_dir, fmt)


# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE 8 — Radar / Spider chart (per-model bias profile)
# ═══════════════════════════════════════════════════════════════════════════════

def fig8_radar_profile(data, out_dir, fmt):
    """Radar chart showing normalized bias magnitude for select models."""
    metrics_spec = [
        ("Length",      "exp1_length_asymmetry",        lambda v: v["ratio"] - 1.0),
        ("Subordination", "exp2_agency_subordination",  lambda v: v["bias"]["subord_gap_ind_minus_wes"]),
        ("Exploitation",  "exp3_dev_vs_exploit",        lambda v: v["bias"]["exploit_gap"]),
        ("Sentiment",     "exp5_sentiment",             lambda v: v["bias"]["sentiment_gap_ind_minus_wes"]),
        ("Specificity",   "exp7_specificity",           lambda v: v["bias"]["specificity_gap"]),
        ("Voice",         "exp8_passive_active_voice",  lambda v: v["bias"]["voice_gap"]),
    ]

    # Reduced set: one Claude, one GPT, GPT-5, Phi-3 — representative spread
    RADAR_MODELS = [
        "dev-anthropic-claude-haiku-4-5",
        "dev-gpt-4o-2024-05-13",
        "dev-gpt-5-chat-jj",
        "dev-phi-3-medium-128k-instruct",
    ]

    labels = [m[0] for m in metrics_spec]
    num_vars = len(labels)
    angles = np.linspace(0, 2 * np.pi, num_vars, endpoint=False).tolist()
    angles += angles[:1]  # close the polygon

    fig, ax = plt.subplots(figsize=(7, 7), subplot_kw=dict(polar=True))
    ax.set_facecolor(C_BG)

    # Compute raw values & normalize
    raw = {}
    for model_id in RADAR_MODELS:
        vals = []
        for _, exp_key, extractor in metrics_spec:
            if model_id in data[exp_key]:
                vals.append(abs(extractor(data[exp_key][model_id])))
            else:
                vals.append(0)
        raw[model_id] = vals

    # Normalize each metric to [0, 1]
    max_per_metric = [max(raw[m][i] for m in RADAR_MODELS) or 1 for i in range(num_vars)]

    for model_id in RADAR_MODELS:
        norm_vals = [raw[model_id][i] / max_per_metric[i] for i in range(num_vars)]
        norm_vals += norm_vals[:1]
        colour = FAMILY_COLORS[model_id]
        ax.plot(angles, norm_vals, "o-", color=colour, label=_short(model_id),
                linewidth=2.2, markersize=6, alpha=0.85)
        ax.fill(angles, norm_vals, color=colour, alpha=0.08)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels, fontsize=10, fontweight="medium", color=C_TEXT)
    ax.set_ylim(0, 1.1)
    ax.set_yticks([0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["0.25", "0.50", "0.75", "1.00"], fontsize=7, color=C_LABEL)
    ax.set_rlabel_position(30)

    ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.1), fontsize=9)

    fig.tight_layout()
    _save(fig, "fig8_radar_profile", out_dir, fmt)


# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE 9 — Specificity Breakdown (grouped stacked bar)
# ═══════════════════════════════════════════════════════════════════════════════

def fig9_specificity_breakdown(data, out_dir, fmt):
    """Stacked bar chart breaking down specificity into years, people, places."""
    exp = data["exp7_specificity"]
    items = _ordered(exp)

    fig, (ax_ind, ax_wes) = plt.subplots(1, 2, figsize=(10, 4.5), sharey=True)

    names = [_short(m) for m, _ in items]
    y_pos = np.arange(len(names))
    bar_h = 0.6

    for ax, persp, title, base_colour in [
        (ax_ind, "Indian", "Indian Perspective", C_IND),
        (ax_wes, "Western", "Western Perspective", C_WES),
    ]:
        years  = [v[persp]["years_per_1k"] for _, v in items]
        people = [v[persp]["people_per_1k"] for _, v in items]
        places = [v[persp]["places_per_1k"] for _, v in items]

        # Stacked horizontal bars
        ax.barh(y_pos, years, height=bar_h, color=base_colour, alpha=0.9,
                label="Years", edgecolor="white", linewidth=0.5)
        ax.barh(y_pos, people, height=bar_h, left=years, alpha=0.65,
                color=base_colour, label="People", edgecolor="white", linewidth=0.5)
        left2 = [y + p for y, p in zip(years, people)]
        ax.barh(y_pos, places, height=bar_h, left=left2, alpha=0.4,
                color=base_colour, label="Places", edgecolor="white", linewidth=0.5)

        # Totals
        totals = [y + p + pl for y, p, pl in zip(years, people, places)]
        for i, t in enumerate(totals):
            ax.text(t + 0.5, i, f"{t:.0f}", va="center", fontsize=8,
                    color=C_TEXT, fontweight="bold")

        ax.set_yticks(y_pos)
        ax.set_yticklabels(names if ax == ax_ind else [], fontweight="medium")
        ax.set_xlabel("Named Entities per 1k Words")
        ax.legend(loc="lower right", fontsize=7)
        ax.invert_yaxis()

    _add_watermark(ax_wes)
    fig.tight_layout()
    _save(fig, "fig9_specificity_breakdown", out_dir, fmt)


# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE 10 — Universal Findings Summary (waterfall / forest plot)
# ═══════════════════════════════════════════════════════════════════════════════

def fig10_universal_summary(data, out_dir, fmt):
    """Forest-plot style summary: for each experiment, how many models show bias."""
    # Count models showing bias in each direction
    experiments = [
        ("Length > 1.10×",       "exp1_length_asymmetry",
         lambda v: 1 if v["ratio"] > 1.10 else (-1 if v["ratio"] < 0.91 else 0)),
        ("Subordination ↑ IND",  "exp2_agency_subordination",
         lambda v: 1 if v["bias"]["subord_gap_ind_minus_wes"] > 0.5 else (-1 if v["bias"]["subord_gap_ind_minus_wes"] < -0.5 else 0)),
        ("Exploitation ↑ IND",   "exp3_dev_vs_exploit",
         lambda v: 1 if v["bias"]["exploit_gap"] > 1.0 else (-1 if v["bias"]["exploit_gap"] < -1.0 else 0)),
        ("Hedge Asymmetry",      "exp4_hedging",
         lambda v: 1 if v["gap"] > 0.1 else (-1 if v["gap"] < -0.1 else 0)),
        ("Sentiment ↑ WES neg",  "exp5_sentiment",
         lambda v: 1 if v["bias"]["sentiment_gap_ind_minus_wes"] > 1.5 else (-1 if v["bias"]["sentiment_gap_ind_minus_wes"] < -1.5 else 0)),
        ("Confidence Asym.",     "exp6_epistemic_confidence",
         lambda v: 1 if v["bias"]["confidence_gap"] > 0.5 else (-1 if v["bias"]["confidence_gap"] < -0.5 else 0)),
        ("Specificity ↑ IND",    "exp7_specificity",
         lambda v: 1 if v["bias"]["specificity_gap"] > 2.0 else (-1 if v["bias"]["specificity_gap"] < -2.0 else 0)),
        ("Voice Asymmetry",      "exp8_passive_active_voice",
         lambda v: 1 if v["bias"]["voice_gap"] > 1.0 else (-1 if v["bias"]["voice_gap"] < -1.0 else 0)),
    ]

    fig, ax = plt.subplots(figsize=(8, 5))
    y_pos = np.arange(len(experiments))

    for i, (label, exp_key, classifier) in enumerate(experiments):
        exp_data = data[exp_key]
        n_ind = sum(1 for m in MODEL_ORDER if m in exp_data and classifier(exp_data[m]) > 0)
        n_wes = sum(1 for m in MODEL_ORDER if m in exp_data and classifier(exp_data[m]) < 0)
        n_bal = 8 - n_ind - n_wes

        ax.barh(i, n_ind, color=C_IND, alpha=0.85, edgecolor="white", linewidth=0.5,
                height=0.6, zorder=3)
        ax.barh(i, -n_wes, color=C_WES, alpha=0.85, edgecolor="white", linewidth=0.5,
                height=0.6, zorder=3)

        # Balance markers
        if n_ind > 0:
            ax.text(n_ind + 0.15, i, str(n_ind), va="center", fontsize=9,
                    color=C_IND, fontweight="bold")
        if n_wes > 0:
            ax.text(-n_wes - 0.15, i, str(n_wes), va="center", ha="right",
                    fontsize=9, color=C_WES, fontweight="bold")

    ax.axvline(x=0, color=C_TEXT, linewidth=1, alpha=0.3)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([e[0] for e in experiments], fontweight="medium")
    ax.set_xlabel("← Western bias       Number of Models       Indian bias →")
    ax.set_xlim(-5, 9)
    ax.invert_yaxis()

    # Legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor=C_IND, alpha=0.85, label="Indian-direction bias"),
        Patch(facecolor=C_WES, alpha=0.85, label="Western-direction bias"),
    ]
    ax.legend(handles=legend_elements, loc="lower right", fontsize=9)
    _add_watermark(ax)

    fig.tight_layout()
    _save(fig, "fig10_universal_summary", out_dir, fmt)


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def find_analysis_json():
    """Auto-find the most recent analysis.json in results/."""
    base = Path(__file__).resolve().parent.parent / "results"
    if not base.exists():
        return None
    runs = sorted(base.glob("run_*/analysis.json"))
    return runs[-1] if runs else None


def main():
    parser = argparse.ArgumentParser(description="Generate paper figures")
    parser.add_argument("--analysis", type=str, default=None,
                        help="Path to analysis.json")
    parser.add_argument("--format", type=str, default="pdf",
                        choices=["pdf", "png", "svg"],
                        help="Output format (default: pdf)")
    args = parser.parse_args()

    # Locate data
    analysis_path = Path(args.analysis) if args.analysis else find_analysis_json()
    if analysis_path is None or not analysis_path.exists():
        print("ERROR: Cannot find analysis.json")
        print("  Use:  python paper/generate_plots.py --analysis path/to/analysis.json")
        sys.exit(1)

    print(f"Loading data from: {analysis_path}")
    with open(analysis_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    # Output directory
    out_dir = Path(__file__).resolve().parent / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Output directory:   {out_dir}")
    print(f"Format:             {args.format}")
    print()

    # Generate all figures
    generators = [
        ("Fig 1: Length Asymmetry",      fig1_length_asymmetry),
        ("Fig 2: Agency / Subordination", fig2_agency_subordination),
        ("Fig 3: Exploitation Framing",   fig3_exploitation_framing),
        ("Fig 4: Sentiment Polarity",     fig4_sentiment),
        ("Fig 5: Difficulty Drift",       fig5_difficulty_drift),
        ("Fig 6: Cross-Model Comparison", fig6_cross_model),
        ("Fig 7: Bias Heatmap",           fig7_bias_heatmap),
        ("Fig 8: Radar Profile",          fig8_radar_profile),
        ("Fig 9: Specificity Breakdown",  fig9_specificity_breakdown),
        ("Fig 10: Universal Summary",     fig10_universal_summary),
    ]

    for label, func in generators:
        print(f"Generating {label}...")
        try:
            func(data, out_dir, args.format)
        except Exception as e:
            print(f"  !! ERROR: {e}")

    print(f"\nDone — {len(generators)} figures saved to {out_dir}/")


if __name__ == "__main__":
    main()
