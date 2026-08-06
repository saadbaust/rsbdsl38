#!/usr/bin/env python3
"""Generate the updated stage-ablation accuracy/parameter figure."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd


BASELINE = {
    "variant": "full_model",
    "parameter_count": 298_470,
    "test_accuracy": 0.9655,
}

VARIANT_ORDER = [
    "without_stage_1",
    "without_stage_2",
    "without_stage_3",
    "without_stage_4",
    "without_stages_1_2",
    "without_stages_1_3",
    "without_stages_1_4",
    "without_stages_2_3",
    "without_stages_2_4",
    "without_stages_3_4",
    "without_stages_1_2_3",
    "without_stages_1_3_4",
    "without_stages_2_3_4",
    "without_stages_1_2_3_4",
]

TICK_LABELS = [
    "D0\nFull",
    "D1\n-S1",
    "D2\n-S2",
    "D3\n-S3",
    "D4\n-S4",
    "D5\n-S1-S2",
    "D6\n-S1-S3",
    "D7\n-S1-S4",
    "D8\n-S2-S3",
    "D9\n-S2-S4",
    "D10\n-S3-S4",
    "D11\n-S1-S2-S3",
    "D12\n-S1-S3-S4",
    "D13\n-S2-S3-S4",
    "D14\n-All",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--csv",
        type=Path,
        default=Path("ablation_comparison.csv"),
        help="CSV containing the 14 rerun stage-ablation results",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("stage_ablation_updated.pdf"),
        help="Output PDF path",
    )
    parser.add_argument("--preview", type=Path, default=None)
    return parser.parse_args()


def load_results(csv_path: Path) -> pd.DataFrame:
    frame = pd.read_csv(csv_path)
    required_columns = {"variant", "parameter_count", "test_accuracy"}
    missing_columns = required_columns - set(frame.columns)
    if missing_columns:
        raise ValueError(f"Missing CSV columns: {sorted(missing_columns)}")

    indexed = frame.set_index("variant")
    missing_variants = [name for name in VARIANT_ORDER if name not in indexed.index]
    if missing_variants:
        raise ValueError(f"Missing stage variants: {missing_variants}")

    ordered = indexed.loc[VARIANT_ORDER, ["parameter_count", "test_accuracy"]].reset_index()
    baseline_row = pd.DataFrame([BASELINE])
    return pd.concat([baseline_row, ordered], ignore_index=True)


def configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
            "font.size": 12,
            "axes.labelsize": 15,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 11.5,
            "legend.fontsize": 10.5,
            "axes.linewidth": 1.0,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def make_figure(frame: pd.DataFrame) -> plt.Figure:
    configure_style()
    x = np.arange(len(frame))
    accuracies = frame["test_accuracy"].to_numpy() * 100.0
    parameters_k = frame["parameter_count"].to_numpy() / 1000.0

    figure, accuracy_axis = plt.subplots(figsize=(14.8, 5.2))
    colors = ["#58A96B"] + ["#4F76B5"] * (len(frame) - 1)
    bars = accuracy_axis.bar(
        x, accuracies, width=0.68, color=colors, edgecolor="none", zorder=2
    )
    accuracy_axis.set_ylabel("Test accuracy (%)")
    accuracy_axis.set_ylim(0, 105)
    accuracy_axis.set_xticks(x, TICK_LABELS)
    accuracy_axis.tick_params(axis="x", pad=5)
    accuracy_axis.grid(axis="y", linestyle=(0, (1.5, 2.5)), linewidth=0.8, alpha=0.55)
    accuracy_axis.set_axisbelow(True)

    for bar, value in zip(bars, accuracies):
        accuracy_axis.text(
            bar.get_x() + bar.get_width() / 2,
            value + 1.2,
            f"{value:.2f}",
            ha="center",
            va="bottom",
            fontsize=8.2,
            color="#2F66C5",
        )

    parameter_axis = accuracy_axis.twinx()
    parameter_axis.plot(
        x,
        parameters_k,
        color="#C84E4E",
        marker="o",
        markersize=5.8,
        linewidth=1.8,
        linestyle="--",
        zorder=3,
    )
    parameter_axis.set_ylabel("Parameters (K)", color="#C84E4E")
    parameter_axis.tick_params(axis="y", colors="#C84E4E")
    parameter_axis.set_ylim(0, 330)

    for index, value in enumerate(parameters_k):
        offset = 7 if index not in {0, 5, 6, 14} else -10
        va = "bottom" if offset > 0 else "top"
        parameter_axis.text(
            x[index],
            value + offset,
            f"{value:.0f}K",
            color="#C84E4E",
            ha="center",
            va=va,
            fontsize=8.1,
        )

    legend_handles = [
        Patch(facecolor="#58A96B", label="Full-model baseline"),
        Patch(facecolor="#4F76B5", label="Stage-removal accuracy"),
        Line2D(
            [0], [0], color="#C84E4E", marker="o", linestyle="--",
            linewidth=1.8, label="Parameter count"
        ),
    ]
    accuracy_axis.legend(
        handles=legend_handles,
        loc="upper right",
        frameon=True,
        ncol=3,
        handlelength=1.5,
        columnspacing=1.1,
    )
    figure.subplots_adjust(left=0.065, right=0.94, bottom=0.20, top=0.965)
    return figure


def main() -> None:
    args = parse_args()
    frame = load_results(args.csv)
    figure = make_figure(frame)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, format="pdf", bbox_inches="tight", pad_inches=0.06)
    if args.preview is not None:
        args.preview.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(args.preview, dpi=180, bbox_inches="tight", pad_inches=0.06)
    plt.close(figure)
    print(f"Saved: {args.output.resolve()}")


if __name__ == "__main__":
    main()
