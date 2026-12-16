"""Draw a comparison chart and print its table:  python -m mini.plot [main|hard|houses]"""
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .run import HARD_LR, OUTPUTS, SETTINGS, load, summarise

# Fixed colour and marker per design.
STYLE = {"encoder": ("Scratch encoder", "#b5388a", "o"),
         "encoder_free": ("Encoder-free", "#f47230", "s"),
         "in_fusion": ("In-fusion", "#00b894", "v")}
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
METRICS = [("All picture questions (% right)", lambda r: r["avg_vqa"]),
           ("Reading the printed number (% right)", lambda r: r["vqa"]["digits"]),
           ("Held-out caption loss (lower is better)", lambda r: r["caption_loss"])]


CHARTS = {"main": "results/comparison.png", "hard": "results/comparison-hard.png",
          "houses": "results/comparison-houses.png"}


def own_rate(name, rows):
    """The runs of a comparison: the shared learning rate in the main one, each design's own in the others."""
    return [r for r in rows if r["lr"] == (SETTINGS.lr if name == "main" else HARD_LR[r["design"]])]


def several_questions(rows):
    """With a single question type the average repeats it."""
    return len(rows[0]["vqa"]) > 1


def draw(rows, path):
    seeds = len({r["seed"] for r in rows})
    metrics = METRICS if several_questions(rows) else METRICS[1:]
    fig, axes = plt.subplots(1, len(metrics), figsize=(13 * len(metrics) / 3, 4.6), facecolor="white")
    for ax, (title, metric) in zip(axes, metrics):
        stats = summarise(rows, metric)
        for i, (design, (_, color, marker)) in enumerate(STYLE.items()):
            pts = sorted((b, *v) for (d, b), v in stats.items() if d == design)
            if not pts:
                continue
            x, mean, low, high = zip(*pts)
            x = [v * 1.025 ** (i - 1) for v in x]  # nudge apart so the seed ranges stay readable
            ax.vlines(x, low, high, color=color, lw=2, alpha=0.45)
            ax.plot(x, mean, color=color, marker=marker, lw=2, ms=8, mec="white", mew=1.2,
                    clip_on=False, zorder=3)
        ax.set_xscale("log")
        ticks = sorted({r["budget"] for r in rows})
        ax.set_xticks(ticks, [f"{t / 1e12:.0f}" for t in ticks])
        ax.minorticks_off()
        ax.set_title(title, loc="left", fontsize=11, color=INK)
        ax.set_xlabel("Training compute (trillion operations)", fontsize=9, color=MUTED)
        ax.tick_params(colors=MUTED, labelsize=9, length=0, pad=8)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
        ax.set_ylim(bottom=0)
    handles = [plt.Line2D([], [], color=c, marker=m, lw=2, ms=8, mec="white", label=n) for n, c, m in STYLE.values()]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.01, 0.99), ncol=3, frameon=False,
               fontsize=10, labelcolor=INK)
    note = f"Mean of {seeds} seeds; bars show lowest to highest" if seeds > 1 else "One seed per design: provisional"
    fig.text(0.99, 0.95, note, ha="right", fontsize=9, color=MUTED)
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    fig.savefig(path, dpi=160)
    return fig


def draw_rates(rows, path):
    """Average picture-question score against learning rate, one panel per budget."""
    budgets = sorted({r["budget"] for r in rows})
    fig, axes = plt.subplots(1, len(budgets), figsize=(10, 4.4), facecolor="white", sharey=True)
    for ax, budget, size in zip(axes, budgets, ("Small", "Medium")):
        for design, (_, color, marker) in STYLE.items():
            pts = sorted((r["lr"], r["avg_vqa"]) for r in rows if (r["design"], r["budget"]) == (design, budget))
            ax.plot(*zip(*pts), color=color, marker=marker, lw=2, ms=8, mec="white", mew=1.2, clip_on=False, zorder=3)
        ticks = sorted({r["lr"] for r in rows})
        names = {0.25: "quarter", 0.5: "half", 1: "normal", 2: "double"}
        ax.set_xscale("log")
        ax.set_xticks(ticks, [names[round(t / SETTINGS.lr, 2)] for t in ticks])
        ax.minorticks_off()
        ax.set_title(f"{size} compute: picture questions (% right)", loc="left", fontsize=11, color=INK)
        ax.set_xlabel("Learning rate, relative to the main run", fontsize=9, color=MUTED)
        ax.tick_params(colors=MUTED, labelsize=9, length=0, pad=8)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
        ax.set_ylim(0, 100)
    handles = [plt.Line2D([], [], color=c, marker=m, lw=2, ms=8, mec="white", label=n) for n, c, m in STYLE.values()]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.01, 0.99), ncol=3, frameon=False,
               fontsize=10, labelcolor=INK)
    fig.text(0.99, 0.94, "One seed per point", ha="right", fontsize=9, color=MUTED)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(path, dpi=160)


def table(rows):
    average = [("VQA", lambda r: r["avg_vqa"])] if several_questions(rows) else []
    cols = [*average, *[(q, lambda r, q=q: r["vqa"][q]) for q in rows[0]["vqa"]],
            ("wrong img", lambda r: r["avg_vqa_wrong_image"]), ("caption", lambda r: r["caption_loss"]),
            ("text QA", lambda r: r["text_qa"]), ("text loss", lambda r: r["text_loss"])]
    stats = {n: summarise(rows, f) for n, f in cols}
    print("| Compute (T) | Design | " + " | ".join(n for n, _ in cols) + " |")
    print("|" + "---|" * (len(cols) + 2))
    for b, d in sorted({(r["budget"], r["design"]) for r in rows}):
        cells = []
        for n, _ in cols:
            mean, low, high = stats[n][d, b]
            p = 3 if "loss" in n or n == "caption" else 1
            cells.append(f"{mean:.{p}f} ({low:.{p}f}-{high:.{p}f})")
        print(f"| {b / 1e12:.0f} | {STYLE[d][0]} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    name = sys.argv[1] if len(sys.argv) > 1 else "main"
    if name not in CHARTS:
        raise SystemExit(__doc__)
    everything = load(OUTPUTS[name])
    rows = own_rate(name, everything)
    draw(rows, CHARTS[name])
    table(rows)
    if name == "main":  # its file also holds the learning-rate check
        tried = {r["budget"] for r in everything if r["lr"] != SETTINGS.lr}
        if tried:
            draw_rates([r for r in everything if r["seed"] == 0 and r["budget"] in tried], "results/learning-rate.png")
        for lr in sorted({r["lr"] for r in everything} - {SETTINGS.lr}):
            print(f"\nLearning rate {lr}:\n")
            table([r for r in everything if r["lr"] == lr])
