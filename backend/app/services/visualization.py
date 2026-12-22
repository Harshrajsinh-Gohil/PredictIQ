"""Server-side static charts rendered with Matplotlib for PDF reports (blueprint 6.11)."""
from __future__ import annotations

import io

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# Colour-blind-safe palette (Okabe-Ito).
PALETTE = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9", "#D55E00", "#F0E442", "#000000"]


def _finish(fig) -> bytes:
    buffer = io.BytesIO()
    fig.tight_layout()
    fig.savefig(buffer, format="png", dpi=130, facecolor="white")
    plt.close(fig)
    return buffer.getvalue()


def bar_chart(labels: list[str], values: list[float | None], title: str, ylabel: str, *, horizontal: bool = False) -> bytes | None:
    pairs = [(str(l), v) for l, v in zip(labels, values) if v is not None]
    if not pairs:
        return None
    labels_clean = [p[0][:38] for p in pairs]
    vals = [float(p[1]) for p in pairs]
    fig, ax = plt.subplots(figsize=(7.2, 3.9))
    if horizontal:
        y = np.arange(len(vals))
        colors = [PALETTE[0]] * len(vals)
        ax.barh(y, vals, color=colors)
        ax.set_yticks(y)
        ax.set_yticklabels(labels_clean, fontsize=8)
        ax.invert_yaxis()
        ax.set_xlabel(ylabel, fontsize=8)
    else:
        x = np.arange(len(vals))
        ax.bar(x, vals, color=PALETTE[0])
        ax.set_xticks(x)
        ax.set_xticklabels(labels_clean, rotation=25, ha="right", fontsize=8)
        ax.set_ylabel(ylabel, fontsize=8)
        ax.tick_params(axis="y", labelsize=8)
    ax.set_title(title, fontsize=10)
    ax.grid(axis="y" if not horizontal else "x", alpha=0.25)
    ax.set_axisbelow(True)
    return _finish(fig)


def grouped_bar_chart(labels: list[str], series: list[tuple[str, list[float | None]]], title: str, ylabel: str) -> bytes | None:
    if not labels or not series:
        return None
    fig, ax = plt.subplots(figsize=(7.2, 3.9))
    x = np.arange(len(labels))
    width = 0.8 / max(1, len(series))
    for i, (name, values) in enumerate(series):
        vals = [0.0 if v is None else float(v) for v in values]
        ax.bar(x + (i - (len(series) - 1) / 2) * width, vals, width=width, label=name, color=PALETTE[i % len(PALETTE)])
    ax.set_xticks(x)
    ax.set_xticklabels([l[:22] for l in labels], rotation=25, ha="right", fontsize=8)
    ax.set_ylabel(ylabel, fontsize=8)
    ax.set_title(title, fontsize=10)
    ax.legend(fontsize=7, frameon=False)
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    return _finish(fig)


def confusion_matrix_chart(matrix: list[list[int]], labels: list[str], title: str) -> bytes | None:
    if not matrix:
        return None
    arr = np.asarray(matrix, dtype=float)
    n = arr.shape[0]
    fig, ax = plt.subplots(figsize=(4.8, 4.0))
    im = ax.imshow(arr, cmap="Blues")
    ax.set_xticks(np.arange(n))
    ax.set_yticks(np.arange(n))
    short = [str(l)[:10] for l in labels]
    ax.set_xticklabels(short, fontsize=7, rotation=30, ha="right")
    ax.set_yticklabels(short, fontsize=7)
    ax.set_xlabel("Predicted", fontsize=8)
    ax.set_ylabel("Actual", fontsize=8)
    ax.set_title(title, fontsize=10)
    vmax = arr.max() if arr.size else 1
    for i in range(n):
        for j in range(n):
            value = int(arr[i, j])
            ax.text(j, i, str(value), ha="center", va="center", fontsize=8, color="white" if value > vmax * 0.55 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    return _finish(fig)


def line_chart(curves: list[dict], title: str, xlabel: str, ylabel: str, diagonal: bool = False) -> bytes | None:
    if not curves:
        return None
    fig, ax = plt.subplots(figsize=(6.0, 4.0))
    drawn = False
    for i, curve in enumerate(curves[:8]):
        x = curve.get("x") or []
        y = curve.get("y") or []
        if not x or not y:
            continue
        label = str(curve.get("label", f"curve {i + 1}"))
        auc = curve.get("auc", curve.get("ap"))
        if auc is not None:
            label += f" (score {float(auc):.3f})"
        ax.plot(x, y, color=PALETTE[i % len(PALETTE)], label=label, linewidth=1.6)
        drawn = True
    if not drawn:
        plt.close(fig)
        return None
    if diagonal:
        ax.plot([0, 1], [0, 1], linestyle="--", color="#888888", linewidth=1)
    ax.set_xlabel(xlabel, fontsize=8)
    ax.set_ylabel(ylabel, fontsize=8)
    ax.set_title(title, fontsize=10)
    ax.legend(fontsize=7, frameon=False)
    ax.grid(alpha=0.25)
    return _finish(fig)


def scatter_actual_predicted(actual: list[float], predicted: list[float], title: str) -> bytes | None:
    if not actual or not predicted:
        return None
    a = np.asarray(actual, dtype=float)
    p = np.asarray(predicted, dtype=float)
    fig, ax = plt.subplots(figsize=(5.2, 4.2))
    ax.scatter(a, p, s=12, alpha=0.6, color=PALETTE[0])
    lo = float(min(a.min(), p.min()))
    hi = float(max(a.max(), p.max()))
    ax.plot([lo, hi], [lo, hi], linestyle="--", color=PALETTE[5], linewidth=1)
    ax.set_xlabel("Actual", fontsize=8)
    ax.set_ylabel("Predicted", fontsize=8)
    ax.set_title(title, fontsize=10)
    ax.grid(alpha=0.25)
    return _finish(fig)


def residual_plot(predicted: list[float], residual: list[float], title: str) -> bytes | None:
    if not predicted or not residual:
        return None
    p = np.asarray(predicted, dtype=float)
    r = np.asarray(residual, dtype=float)
    fig, ax = plt.subplots(figsize=(5.2, 4.2))
    ax.scatter(p, r, s=12, alpha=0.6, color=PALETTE[2])
    ax.axhline(0.0, linestyle="--", color=PALETTE[5], linewidth=1)
    ax.set_xlabel("Predicted", fontsize=8)
    ax.set_ylabel("Residual (actual - predicted)", fontsize=8)
    ax.set_title(title, fontsize=10)
    ax.grid(alpha=0.25)
    return _finish(fig)


def calibration_chart(bins: list[dict], title: str) -> bytes | None:
    if not bins:
        return None
    fig, ax = plt.subplots(figsize=(5.0, 4.0))
    x = [b.get("mean_predicted") for b in bins]
    y = [b.get("fraction_positive") for b in bins]
    ax.plot([0, 1], [0, 1], linestyle="--", color="#888888", linewidth=1, label="perfect calibration")
    ax.plot(x, y, marker="o", color=PALETTE[0], linewidth=1.6, label="model")
    ax.set_xlabel("Mean predicted probability", fontsize=8)
    ax.set_ylabel("Observed frequency", fontsize=8)
    ax.set_title(title, fontsize=10)
    ax.legend(fontsize=7, frameon=False)
    ax.grid(alpha=0.25)
    return _finish(fig)
