"""Regenerate the report figures from the saved CSE303 results."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

import matplotlib as mpl
import numpy as np

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.ticker import LogLocator, MaxNLocator, NullFormatter

PERCENTS = (20, 40, 60, 80, 100)
MODELS = {
    "logistic_regression": ("LR", "#245888", "o", "-"),
    "knn": ("KNN", "#a5440a", "s", "--"),
    "random_forest": ("RF", "#176b4e", "^", "-."),
}
MILLIJOULES_PER_KWH = 3_600_000_000
COLUMN_INCHES = 3.36


def read_results(results):
    with (results / "raw_results.csv").open(newline="", encoding="utf-8") as stream:
        raw = defaultdict(list)
        for row in csv.DictReader(stream):
            raw[row["model"], int(row["train_percent"])].append(row)
    metrics = {}
    with (results / "summary.csv").open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            group = row["model"], int(row["train_percent"])
            samples = raw[group]
            if group in metrics or row["status"] != "complete" or row["n"] != "5":
                raise ValueError(f"Unexpected summary row for {group}")
            if sorted(int(sample["seed"]) for sample in samples) != list(range(42, 47)):
                raise ValueError(f"Unexpected run seeds for {group}")
            values = {
                key.removesuffix("_mean"): (float(item), float(row[key.removesuffix("_mean") + "_std"]))
                for key, item in row.items() if key.endswith("_mean")
            }
            for phase in ("train", "inference"):
                delta = [float(s[f"{phase}_peak_rss_mib"]) - float(s[f"{phase}_baseline_rss_mib"])
                         for s in samples]
                values[f"{phase}_delta_rss_mib"] = mean(delta), stdev(delta)
            sizes = [int(s["model_pickle_bytes"]) / 1024 for s in samples]
            values["model_kib"] = mean(sizes), stdev(sizes)
            metrics[group] = values
    expected = {(model, percent) for model in MODELS for percent in PERCENTS}
    if set(metrics) != expected or set(raw) != expected:
        raise ValueError("Expected the complete 3-model by 5-size result matrix")
    counts = [int(raw["logistic_regression", percent][0]["n_train"]) for percent in PERCENTS]
    return metrics, np.array(counts, dtype=float)


def series(metrics, model, field, scale=1):
    return np.array([metrics[model, p][field] for p in PERCENTS], dtype=float).T * scale


def create_grid(rows, percent_axis=False, ylabel=None, legend_lines=True):
    heights = {1: 1.68, 2: 2.53, 3: 3.40}
    fig, axes = plt.subplots(rows, 2, figsize=(COLUMN_INCHES, heights[rows]),
                             squeeze=False)
    fig.subplots_adjust(left=0.18 if ylabel else 0.153, right=0.970,
                        bottom={1: 0.255, 2: 0.157, 3: 0.117}[rows],
                        top={1: 0.755, 2: 0.822, 3: 0.87}[rows],
                        wspace=0.33 if rows == 3 else 0.46,
                        hspace=0.43 if percent_axis else 0.63)
    for ax in axes.flat:
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(length=2.0, pad=1.3)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.grid(axis="y", color="#d0d0d0", linewidth=0.4, zorder=0)
    if percent_axis:
        for ax in axes.flat:
            ax.set_xticks(PERCENTS)
            ax.set_xlim(12, 108)
        for ax in axes[:-1].flat:
            ax.tick_params(labelbottom=False)
        fig.supxlabel("Training pool used (%)", y=0.025)
    if ylabel:
        fig.supylabel(ylabel, x=0.013, y=0.52)
    handles = [Line2D([], [], label=label, color=color, marker=marker,
                      linestyle=line if legend_lines else "none", markersize=3.5, linewidth=0.9)
               for label, color, marker, line in MODELS.values()]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.54, 0.997),
               ncol=3, frameon=False, handlelength=1.65, columnspacing=1.3, borderpad=0)
    return fig, axes.flat


def format_log(axis):
    axis.set_major_locator(LogLocator(base=10, numticks=6))
    axis.set_minor_formatter(NullFormatter())
    axis.set_tick_params(which="minor", length=1.0, width=0.4)


def curve_panel(ax, metrics, title, field, scale=1, logarithmic=False):
    ax.set_title(title)
    if logarithmic:
        ax.set_yscale("log")
        format_log(ax.yaxis)
    for model, (_, color, marker, line) in MODELS.items():
        values, errors = series(metrics, model, field, scale)
        ax.errorbar(PERCENTS, values, yerr=errors, color=color, marker=marker, linestyle=line,
                    markersize=3.1, linewidth=0.95, elinewidth=0.65, capsize=2)


def write_curves(metrics, output, name, specs, ylabel=None):
    fig, axes = create_grid(len(specs) // 2, percent_axis=True, ylabel=ylabel)
    for ax, spec in zip(axes, specs):
        curve_panel(ax, metrics, *spec)
    save(fig, output, name)


def write_tradeoff(metrics, output):
    fig, axes = create_grid(3, ylabel="Test F1 score", legend_lines=False)
    fields = (
        ("(a) Fit energy (mJ)", "train_energy_kwh", MILLIJOULES_PER_KWH, True),
        ("(b) Inference energy (mJ)", "inference_energy_kwh", MILLIJOULES_PER_KWH, True),
        ("(c) Fit time (ms)", "train_seconds", 1000, True),
        ("(d) Inference time (ms)", "inference_seconds", 1000, True),
        ("(e) Pickle size (KiB)", "model_kib", 1, True),
        ("(f) Fit peak RSS (MiB)", "train_peak_rss_mib", 1, False),
    )
    for ax, (title, field, scale, logarithmic) in zip(axes, fields):
        ax.set_title(title)
        if logarithmic:
            ax.set_xscale("log")
            format_log(ax.xaxis)
        else:
            ax.set_xlim(175, 200)
            ax.set_xticks([180, 185, 190, 195])
        ax.set_ylim(0.835, 0.921)
        ax.set_yticks([0.84, 0.87, 0.90])
        if ax.get_subplotspec().colspan.start == 1:
            ax.tick_params(labelleft=False)
        ax.margins(x=0.12)
        for model, (_, color, marker, _) in MODELS.items():
            cost, cost_sd = metrics[model, 100][field]
            f1, f1_sd = metrics[model, 100]["f1"]
            ax.errorbar(cost * scale, f1, xerr=cost_sd * scale, yerr=f1_sd, color=color,
                        marker=marker, linestyle="none", markersize=4, elinewidth=0.7, capsize=2)
    fig.text(0.54, 0.017, "100% training pool (15,216 events)", ha="center")
    save(fig, output, "fig5_tradeoff")


def write_scaling(metrics, counts, output):
    fig, axes = create_grid(1, ylabel="Runtime relative to 20%")
    relative_n = counts / counts[0]
    nlogn = counts * np.log(counts)
    for ax, (title, phase) in zip(axes, (("(a) Training", "train"), ("(b) Inference", "inference"))):
        ax.set_title(title)
        ax.plot(relative_n, relative_n, color="#4b4b4b", linestyle=":", linewidth=0.85)
        guide = nlogn / nlogn[0] if phase == "train" else np.ones(counts.size)
        ax.plot(relative_n, guide, color="#555555", linestyle=(0, (5, 3)), linewidth=0.8)
        for model, (_, color, marker, line) in MODELS.items():
            values, _ = series(metrics, model, f"{phase}_seconds")
            ax.plot(relative_n, values / values[0], color=color, marker=marker,
                    linestyle=line, linewidth=0.9, markersize=3.1)
        ax.set_xticks([1, 2, 3, 4, 5])
        ax.set_xlim(0.79, 5.21)
        ax.set_ylim(0.75, 7.2 if phase == "train" else 5.35)
    fig.supxlabel("Training size relative to 20%", y=0.025)
    save(fig, output, "fig6_scaling")


def save(fig, output, stem):
    fig.savefig(output / (stem + ".png"), dpi=520, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--output", type=Path, default=Path("figures"))
    parser.add_argument("--font-file", type=Path, help="Register a local Times New Roman font if needed.")
    args = parser.parse_args()
    if args.font_file:
        font_manager.fontManager.addfont(args.font_file)
    mpl.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
                         "font.size": 8.7, "axes.titlesize": 8.7, "axes.linewidth": 0.55,
                         "xtick.labelsize": 8.7, "ytick.labelsize": 8.7,
                         "legend.fontsize": 8.7, "figure.labelsize": 9})
    metrics, counts = read_results(args.results)
    args.output.mkdir(parents=True, exist_ok=True)
    write_curves(metrics, args.output, "fig1_runtime", [
        ("(a) Training", "train_seconds", 1000, True),
        ("(b) Inference", "inference_seconds", 1000, True),
    ], ylabel="Time (ms, log scale)")
    write_curves(metrics, args.output, "fig2_memory", [
        ("(a) Training peak", "train_peak_rss_mib"),
        ("(b) Inference peak", "inference_peak_rss_mib"),
        ("(c) Training ΔRSS", "train_delta_rss_mib"),
        ("(d) Pickle size (KiB)", "model_kib", 1, True),
    ], ylabel="Process memory (MiB) in (a)–(c)")
    write_curves(metrics, args.output, "fig3_energy", [
        ("(a) Training", "train_energy_kwh", MILLIJOULES_PER_KWH, True),
        ("(b) Inference", "inference_energy_kwh", MILLIJOULES_PER_KWH, True),
    ], ylabel="Energy (mJ, log scale)")
    write_curves(metrics, args.output, "fig4_classification", [
        ("(a) Accuracy", "accuracy"),
        ("(b) Precision", "precision"),
        ("(c) Recall", "recall"),
        ("(d) F1 score", "f1"),
    ])
    write_tradeoff(metrics, args.output)
    write_scaling(metrics, counts, args.output)


if __name__ == "__main__":
    main()
