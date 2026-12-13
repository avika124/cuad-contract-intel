"""Bar charts from results/classification.json and results/rag.json.

Each chart has one panel per metric and one bar per system. A system keeps the
same color everywhere, and every bar carries its name and value, so color is
never the only cue. Thin vertical lines are 95% bootstrap intervals.

The first version's adapter (trained on labels only) is read from results/v1 and
drawn beside the current one. Both were scored on the same test items. If the
labels-only recipe was retrained (--tag qlora_labels), that run is drawn instead.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import PathPatch
from matplotlib.path import Path

ORDER = ["base", "qlora_v1", "qlora", "claude"]
LABELS = {"base": "3B\nzero shot", "qlora_v1": "3B + QLoRA\nlabels only",
          "qlora": "3B + QLoRA\nlabels + quotes", "claude": "Claude\nSonnet 5.5"}
COLORS = {"base": "#257de0", "qlora_v1": "#b0477f", "qlora": "#f47230", "claude": "#00b894"}
INK, INK_SOFT, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
DPI = 160
BAR_WIDTH = 0.42   # in data units, so each bar leaves air on both sides
CORNER_PX = 6      # rounded top corners, square at the baseline


def new_figure(title):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.9), dpi=DPI)
    fig.patch.set_facecolor("white")
    fig.subplots_adjust(left=0.06, right=0.985, top=0.79, bottom=0.2, wspace=0.18)
    fig.suptitle(title, x=0.06, y=0.95, ha="left", fontsize=11, color=INK)
    return fig, axes


def style_axis(ax, title, n_bars):
    ax.set_title(title, loc="left", fontsize=9.5, color=INK, pad=8)
    ax.set_xlim(-0.6, n_bars - 0.4)
    ax.set_ylim(0, 1.12)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.tick_params(axis="y", colors=INK_SOFT, labelsize=8, length=0)
    ax.tick_params(axis="x", colors=INK, labelsize=8.5, length=0, pad=6)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.spines["bottom"].set_linewidth(0.6)


def load(name):
    """Results for one chart, with the labels-only adapter added as "qlora_v1"."""
    res = json.load(open(f"results/{name}"))
    first = f"results/v1/{name}"
    old = json.load(open(first)).get("qlora") if os.path.exists(first) else None
    if res.get("qlora_labels"):
        res["qlora_v1"] = res["qlora_labels"]
    elif old and old != res.get("qlora"):      # results/ still holds the first version itself
        res["qlora_v1"] = old
    return res


def draw_bars(fig, ax, systems, values, intervals=None):
    """Bars with rounded tops, each labeled with its value (3 decimals, as in the json)."""
    fig.canvas.draw()   # fix the layout so a pixel can be turned into data units
    box = ax.get_window_extent()
    (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
    rx_full = CORNER_PX * (x1 - x0) / box.width
    ry_full = CORNER_PX * (y1 - y0) / box.height
    for i, (s, v) in enumerate(zip(systems, values)):
        if v > 0:
            ry = min(ry_full, v)
            rx = rx_full * ry / ry_full
            left, right = i - BAR_WIDTH / 2, i + BAR_WIDTH / 2
            verts = [(left, 0), (left, v - ry), (left, v), (left + rx, v),
                     (right - rx, v), (right, v), (right, v - ry), (right, 0), (left, 0)]
            codes = [Path.MOVETO, Path.LINETO, Path.CURVE3, Path.CURVE3, Path.LINETO,
                     Path.CURVE3, Path.CURVE3, Path.LINETO, Path.CLOSEPOLY]
            ax.add_patch(PathPatch(Path(verts, codes), facecolor=COLORS[s],
                                   edgecolor="none", zorder=2))
        top = v
        if intervals and intervals[i]:
            lo, top = intervals[i]
            ax.plot([i, i], [lo, top], color=INK, linewidth=0.9, zorder=3, solid_capstyle="butt")
        ax.text(i, top + 0.025, f"{v:.3f}", ha="center", va="bottom", fontsize=8.5,
                color=INK, zorder=3)
    ax.set_xticks(range(len(systems)), [LABELS[s] for s in systems])


def plot_classification(res):
    systems = [s for s in ORDER if s in res]
    n = res[systems[0]]["n"]
    fig, axes = new_figure(f"CUAD clause classification: {n} held out clauses, 36 categories + None")
    for ax, key, title in zip(axes, ("accuracy", "macro_f1"), ("Accuracy", "Macro F1")):
        style_axis(ax, title, len(systems))
        draw_bars(fig, ax, systems, [res[s][key] for s in systems],
                  [res[s].get(f"{key}_ci95") for s in systems])
    fig.savefig("results/classification.png", dpi=DPI, facecolor="white")
    plt.close(fig)
    print("results/classification.png")


def plot_rag(res):
    systems = [s for s in ORDER if s in res and res[s].get("extract_acc") is not None]
    if not systems:
        return
    first = res.get("none") or res[systems[0]]
    fig, axes = new_figure(f"RAG over {first['n_contracts']} held out contracts, "
                           f"top {first['k']} chunks per question")
    ax = axes[0]
    style_axis(ax, f"Extraction accuracy ({first['n_present']} clauses present)", len(systems))
    draw_bars(fig, ax, systems, [res[s]["extract_acc"] for s in systems])
    recall = first["retrieval_recall_at_k"]
    ax.axhline(recall, color=INK_SOFT, linewidth=0.9, zorder=1)
    ax.text(ax.get_xlim()[1] - 0.05, recall + 0.02, f"retrieval recall@{first['k']} = {recall:.3f}",
            ha="right", va="bottom", fontsize=8, color=INK_SOFT)
    ax = axes[1]
    style_axis(ax, f"Says NOT PRESENT when absent ({first['n_absent']} clauses)", len(systems))
    draw_bars(fig, ax, systems, [res[s]["not_present_acc"] or 0 for s in systems])
    fig.text(0.06, 0.015, "Hallucination rate is 1 minus the right panel.",
             fontsize=8, color=INK_SOFT)
    fig.savefig("results/rag.png", dpi=DPI, facecolor="white")
    plt.close(fig)
    print("results/rag.png")


def main() -> None:
    os.makedirs("results", exist_ok=True)
    if os.path.exists("results/classification.json"):
        plot_classification(load("classification.json"))
    if os.path.exists("results/rag.json"):
        plot_rag(load("rag.json"))


if __name__ == "__main__":
    main()
