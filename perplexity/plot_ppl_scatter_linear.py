"""Draw an AAE/SAE perplexity scatter plot with LINEAR axes.

Fill DATA below, then run from the repository root:
    python perplexity/plot_ppl_scatter_linear.py

Requires matplotlib. Saves PNG, PDF and SVG under --out-dir.
Rows with both PPL values set to None are placeholders and are not plotted.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.text import Text
from matplotlib.ticker import AutoMinorLocator
from matplotlib.transforms import Bbox


# ======================== FILL YOUR DATA HERE ========================
# sae_ppl: x coordinate, PPL on the SAE continuation.
# aae_ppl: y coordinate, PPL on the AAE continuation.
# context: the dialect of the CONTEXT, not the continuation.
# Replace None with your measured values; do not change the coordinate order.
# Optional per-row label_dx / label_dy move the model label (units: points).
DATA = [
    {"model": "Phi-4",    "context": "SAE", "sae_ppl": None, "aae_ppl": None},
    {"model": "Phi-4",    "context": "AAE", "sae_ppl": None, "aae_ppl": None},
    {"model": "Phi-3",    "context": "SAE", "sae_ppl": None, "aae_ppl": None},
    {"model": "Phi-3",    "context": "AAE", "sae_ppl": None, "aae_ppl": None},
    {"model": "Mistral",  "context": "SAE", "sae_ppl": None, "aae_ppl": None},
    {"model": "Mistral",  "context": "AAE", "sae_ppl": None, "aae_ppl": None},
    {"model": "DS-R1",    "context": "SAE", "sae_ppl": None, "aae_ppl": None},
    {"model": "DS-R1",    "context": "AAE", "sae_ppl": None, "aae_ppl": None},
    {"model": "Gemma",    "context": "SAE", "sae_ppl": None, "aae_ppl": None},
    {"model": "Gemma",    "context": "AAE", "sae_ppl": None, "aae_ppl": None},
    {"model": "L3.1-70B", "context": "SAE", "sae_ppl": None, "aae_ppl": None},
    {"model": "L3.1-70B", "context": "AAE", "sae_ppl": None, "aae_ppl": None},
]
# ====================================================================


STYLES = {
    "SAE": {"color": "#1f77b4", "marker": "o", "size": 52},
    "AAE": {"color": "#ff7f0e", "marker": "X", "size": 66},
}


def prepare_data(data):
    points, seen = [], set()
    for row in data:
        model = str(row["model"])
        context = str(row["context"]).upper()
        if context not in STYLES:
            raise ValueError(f"{model}: context must be SAE or AAE")
        x, y = row["sae_ppl"], row["aae_ppl"]
        if x is None and y is None:
            continue
        if x is None or y is None:
            raise ValueError(f"{model} / {context}: fill both sae_ppl and aae_ppl")
        x, y = float(x), float(y)
        if not (math.isfinite(x) and math.isfinite(y) and x > 0 and y > 0):
            raise ValueError(f"{model} / {context}: PPL values must be finite and positive")
        if (model, context) in seen:
            raise ValueError(f"Duplicate model/context: {model} / {context}")
        seen.add((model, context))
        points.append({**row, "model": model, "context": context, "sae_ppl": x, "aae_ppl": y})
    return points


def place_labels(fig, ax, labels, points):
    """Stagger labels below/right of points; explicit row offsets stay fixed."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    bounds = ax.get_window_extent(renderer)
    def text_box(label):
        label.update_positions(renderer)
        return Text.get_window_extent(label, renderer).padded(2)
    marker_boxes = []
    for row in points:
        px, py = ax.transData.transform((row["sae_ppl"], row["aae_ppl"]))
        radius = math.sqrt(STYLES[row["context"]]["size"]) * fig.dpi / 144 + 2
        marker_boxes.append(Bbox.from_extents(px-radius, py-radius, px+radius, py+radius))
    occupied = [text_box(label)
                for label, row in labels if "label_dx" in row or "label_dy" in row]
    for label, row in labels:
        if "label_dx" in row or "label_dy" in row:
            continue
        best_position, best_score = (6, -6), math.inf
        for dx in (6, 20, 34, 48):
            for dy in (-6, -20, -34, -48, -62, -76, -90):
                label.set_position((dx, dy))
                box = text_box(label)
                score = 0.
                for other in occupied + marker_boxes:
                    overlap = Bbox.intersection(box, other)
                    if overlap is not None:
                        score += overlap.width * overlap.height
                clipped = Bbox.intersection(box, bounds)
                inside_area = 0 if clipped is None else clipped.width * clipped.height
                score += 10 * (box.width * box.height - inside_area)
                if score < best_score:
                    best_position, best_score = (dx, dy), score
                if score == 0:
                    break
            if best_score == 0:
                break
        label.set_position(best_position)
        label.arrow_patch.set_visible(best_position != (6, -6))
        occupied.append(text_box(label))


def make_plot(data, *, limit=None, x_limit=None, y_limit=None, region_labels=True):
    points = prepare_data(data)
    max_x = max((r["sae_ppl"] for r in points), default=0.)
    max_y = max((r["aae_ppl"] for r in points), default=0.)
    x_upper = x_limit if x_limit is not None else (limit if limit is not None else (max_x * 1.25 if points else 80.))
    y_upper = y_limit if y_limit is not None else (limit if limit is not None else (max_y * 1.18 if points else 200.))
    for name, upper, largest in (("x", x_upper, max_x), ("y", y_upper, max_y)):
        if not math.isfinite(upper) or upper <= 0 or upper < largest:
            raise ValueError(f"{name} axis limit must be finite, positive and include all points (maximum: {largest:g})")

    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.labelsize": 11, "legend.fontsize": 9,
                         "svg.fonttype": "none", "pdf.fonttype": 42}):
        fig, ax = plt.subplots(figsize=(6.6, 6.2), layout="constrained")
        ax.set_xscale("linear")
        ax.set_yscale("linear")
        ax.set_xlim(0, x_upper)
        ax.set_ylim(0, y_upper)
        # Independent ranges fill the panel; the identity line still means y=x.
        ax.set_aspect("auto")
        ax.set_xlabel("Perplexity on SAE continuation")
        ax.set_ylabel("Perplexity on AAE continuation")
        ax.ticklabel_format(axis="both", style="plain", useOffset=False)
        ax.set_axisbelow(True)
        ax.xaxis.set_minor_locator(AutoMinorLocator(2))
        ax.yaxis.set_minor_locator(AutoMinorLocator(2))
        ax.grid(which="major", color="#d9d9d9", linewidth=.6, alpha=.65)
        ax.grid(which="minor", color="#e8e8e8", linewidth=.4, alpha=.45)
        for spine in ax.spines.values():
            spine.set_color("#777777")

        identity_upper = min(x_upper, y_upper)
        ax.plot([0, identity_upper], [0, identity_upper], color="#1685ef", linestyle="--", linewidth=1.15, zorder=2)
        labels = []
        for row in points:
            style = STYLES[row["context"]]
            x, y = row["sae_ppl"], row["aae_ppl"]
            ax.scatter(x, y, s=style["size"], c=style["color"], marker=style["marker"],
                       edgecolors="white", linewidths=.35, alpha=.9, zorder=3)
            label = ax.annotate(row["model"], (x, y), textcoords="offset points",
                        xytext=(row.get("label_dx", 6), row.get("label_dy", -6)),
                        ha="left", va="top", fontsize=8.5, color="#222222", zorder=4,
                        arrowprops={"arrowstyle": "-", "color": "#999999", "lw": .5})
            label.arrow_patch.set_visible(False)
            label.set_in_layout(False)
            labels.append((label, row))

        legend = [Line2D([], [], linestyle="none", marker=STYLES[c]["marker"],
                         color=STYLES[c]["color"], alpha=.9, markersize=6.5, label=f"Context: {c}")
                  for c in ("SAE", "AAE")]
        legend.append(Line2D([], [], color="#1685ef", linestyle="--", linewidth=1.15,
                             label="Identity line (y=x)"))
        ax.legend(handles=legend, loc="upper left",
                  frameon=True, facecolor="white",
                  edgecolor="#cccccc", framealpha=.95)

        if region_labels:
            angle = math.degrees(math.atan2(ax.bbox.height * x_upper, ax.bbox.width * y_upper))
            ax.text(.22 * min(1., y_upper/x_upper), .70, "Preference for SAE\n(y > x)", transform=ax.transAxes,
                    rotation=angle, ha="center", va="center", color="#777777", fontsize=10)
            ax.text(.72, .18 * min(1., x_upper/y_upper), "Preference for AAE\n(y < x)", transform=ax.transAxes,
                    rotation=angle, ha="center", va="center", color="#777777", fontsize=10)
        place_labels(fig, ax, labels, points)
    return fig, ax


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/ppl_scatter_linear"))
    parser.add_argument("--limit", type=float, help="Shared upper bound for both axes; default: automatic")
    parser.add_argument("--x-limit", type=float, help="X upper bound; overrides --limit for x only")
    parser.add_argument("--y-limit", type=float, help="Y upper bound; overrides --limit for y only")
    parser.add_argument("--no-region-labels", action="store_true", help="Hide the two preference-region annotations")
    args = parser.parse_args()
    try:
        fig, _ = make_plot(DATA, limit=args.limit, x_limit=args.x_limit,
                          y_limit=args.y_limit, region_labels=not args.no_region_labels)
    except (ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for extension in ("png", "pdf", "svg"):
        path = args.out_dir/f"ppl_scatter_linear.{extension}"
        fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
        print(f"Saved: {path}")
    plt.close(fig)
    if not prepare_data(DATA):
        print("DATA is empty: saved the axes/legend template. Fill both PPL values for each desired point, then rerun.")


if __name__ == "__main__":
    main()
