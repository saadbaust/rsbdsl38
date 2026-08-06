#!/usr/bin/env python3
"""Generate the combined component-and-stage accuracy-drop figure."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import MultipleLocator
import numpy as np
import pandas as pd


BASELINE_ACCURACY = 0.9655

COMPONENT_VARIANTS = [
    ("V8: w/o augmentation", 0.9338),
    ("V10: w/o dropout", 0.9492),
    ("V7: ReLU instead of Swish", 0.9556),
]

STAGE_VARIANTS = [
    ("without_stage_1", "D1: w/o S1", 1),
    ("without_stage_2", "D2: w/o S2", 1),
    ("without_stage_3", "D3: w/o S3", 1),
    ("without_stage_4", "D4: w/o S4", 1),
    ("without_stages_1_2", "D5: w/o S1+S2", 2),
    ("without_stages_1_3", "D6: w/o S1+S3", 2),
    ("without_stages_1_4", "D7: w/o S1+S4", 2),
    ("without_stages_2_3", "D8: w/o S2+S3", 2),
    ("without_stages_2_4", "D9: w/o S2+S4", 2),
    ("without_stages_3_4", "D10: w/o S3+S4", 2),
    ("without_stages_1_2_3", "D11: w/o S1+S2+S3", 3),
    ("without_stages_1_3_4", "D12: w/o S1+S3+S4", 3),
    ("without_stages_2_3_4", "D13: w/o S2+S3+S4", 3),
    ("without_stages_1_2_3_4", "D14: w/o S1+S2+S3+S4", 4),
]

STAGE_COLORS = {
    1: "#4C78A8",
    2: "#59A14F",
    3: "#F28E2B",
    4: "#B44B4B",
}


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
        default=Path("component_ablation_updated.pdf"),
        help="Output PDF path",
    )
    parser.add_argument(
        "--preview",
        type=Path,
        default=None,
        help="Optional PNG preview path",
    )
    return parser.parse_args()


def load_stage_drops(csv_path: Path) -> pd.DataFrame:
    frame = pd.read_csv(csv_path)
    required_columns = {"variant", "test_accuracy"}
    missing_columns = required_columns - set(frame.columns)
    if missing_columns:
        raise ValueError(f"Missing CSV columns: {sorted(missing_columns)}")
    if frame["variant"].duplicated().any():
        duplicates = frame.loc[frame["variant"].duplicated(), "variant"].tolist()
        raise ValueError(f"Duplicate stage variants: {duplicates}")

    indexed = frame.set_index("variant")
    expected = [variant for variant, _, _ in STAGE_VARIANTS]
    missing_variants = [variant for variant in expected if variant not in indexed.index]
    unexpected_variants = sorted(set(indexed.index) - set(expected))
    if missing_variants or unexpected_variants:
        raise ValueError(
            "CSV variants do not match the expected 14 reruns. "
            f"Missing={missing_variants}; unexpected={unexpected_variants}"
        )

    accuracies = pd.to_numeric(indexed.loc[expected, "test_accuracy"], errors="raise")
    if not accuracies.between(0.0, 1.0).all():
        raise ValueError("test_accuracy values must be proportions in the [0, 1] interval")

    return pd.DataFrame(
        {
            "variant": expected,
            "label": [label for _, label, _ in STAGE_VARIANTS],
            "removed_count": [count for _, _, count in STAGE_VARIANTS],
            "drop_pp": (BASELINE_ACCURACY - accuracies.to_numpy()) * 100.0,
        }
    )


def configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
            "font.size": 12.5,
            "axes.titlesize": 15,
            "axes.titleweight": "bold",
            "axes.labelsize": 14,
            "xtick.labelsize": 11.5,
            "ytick.labelsize": 12,
            "legend.fontsize": 10.5,
            "axes.linewidth": 1.0,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def style_axis(axis: plt.Axes) -> None:
    axis.axvline(0, color="black", linewidth=0.9)
    axis.grid(axis="x", linestyle=(0, (1.5, 2.5)), linewidth=0.8, alpha=0.55)
    axis.set_axisbelow(True)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)


def annotate_bars(axis: plt.Axes, bars, values: np.ndarray, offset: float) -> None:
    for bar, value in zip(bars, values):
        axis.text(
            value + offset,
            bar.get_y() + bar.get_height() / 2,
            f"+{value:.2f}",
            va="center",
            ha="left",
            fontsize=10.5,
        )


def make_figure(stage_frame: pd.DataFrame) -> plt.Figure:
    configure_style()
    figure, (component_axis, stage_axis) = plt.subplots(
        2,
        1,
        figsize=(10.0, 8.4),
        gridspec_kw={"height_ratios": [1.0, 4.1]},
    )

    component_labels = [row[0] for row in COMPONENT_VARIANTS]
    component_drops = np.array(
        [(BASELINE_ACCURACY - row[1]) * 100.0 for row in COMPONENT_VARIANTS]
    )
    component_y = np.arange(len(component_labels))
    component_bars = component_axis.barh(
        component_y,
        component_drops,
        height=0.62,
        color="#C44E52",
        edgecolor="black",
        linewidth=0.45,
        zorder=2,
    )
    component_axis.set_yticks(component_y, component_labels)
    component_axis.invert_yaxis()
    component_axis.set_title("(a) Validated component controls", loc="left", pad=8)
    component_axis.set_xlabel("Accuracy drop vs full-model baseline (pp)")
    component_axis.set_xlim(0, 3.85)
    component_axis.xaxis.set_major_locator(MultipleLocator(0.5))
    style_axis(component_axis)
    annotate_bars(component_axis, component_bars, component_drops, offset=0.055)

    stage_drops = stage_frame["drop_pp"].to_numpy()
    stage_labels = stage_frame["label"].tolist()
    stage_counts = stage_frame["removed_count"].astype(int).tolist()
    stage_colors = [STAGE_COLORS[count] for count in stage_counts]
    stage_y = np.arange(len(stage_frame))
    stage_bars = stage_axis.barh(
        stage_y,
        stage_drops,
        height=0.65,
        color=stage_colors,
        edgecolor="black",
        linewidth=0.35,
        zorder=2,
    )
    stage_axis.set_yticks(stage_y, stage_labels)
    stage_axis.invert_yaxis()
    stage_axis.set_title("(b) All rerun stage-removal ablations", loc="left", pad=8)
    stage_axis.set_xlabel("Accuracy drop vs full-model baseline (pp)")
    stage_axis.set_xlim(0, 97.5)
    stage_axis.xaxis.set_major_locator(MultipleLocator(10))
    style_axis(stage_axis)
    annotate_bars(stage_axis, stage_bars, stage_drops, offset=0.9)

    legend_handles = [
        Patch(facecolor=STAGE_COLORS[count], edgecolor="black", linewidth=0.35,
              label=f"{count} stage{'s' if count > 1 else ''} removed")
        for count in (1, 2, 3, 4)
    ]
    stage_axis.legend(
        handles=legend_handles,
        loc="upper right",
        frameon=True,
        ncol=2,
        handlelength=1.3,
        columnspacing=0.9,
        borderpad=0.45,
    )

    figure.subplots_adjust(left=0.245, right=0.975, bottom=0.08, top=0.94, hspace=0.52)
    return figure


def main() -> None:
    args = parse_args()
    stage_frame = load_stage_drops(args.csv)
    figure = make_figure(stage_frame)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, format="pdf", bbox_inches="tight", pad_inches=0.10)
    if args.preview is not None:
        args.preview.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(args.preview, dpi=180, bbox_inches="tight", pad_inches=0.10)
    plt.close(figure)
    print(f"Saved: {args.output.resolve()}")


if __name__ == "__main__":
    main()
