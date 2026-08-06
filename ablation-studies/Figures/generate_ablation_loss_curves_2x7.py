#!/usr/bin/env python3
"""Generate a 2-by-7 loss-curve grid with identical axes in every panel."""

from __future__ import annotations

import argparse
import io
import math
import zipfile
from pathlib import Path, PurePosixPath

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


PANEL_ORDER = [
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

PANEL_TITLES = {
    "without_stage_1": "Without Stage 1",
    "without_stage_2": "Without Stage 2",
    "without_stage_3": "Without Stage 3",
    "without_stage_4": "Without Stage 4",
    "without_stages_1_2": "Without Stages 1 + 2",
    "without_stages_1_3": "Without Stages 1 + 3",
    "without_stages_1_4": "Without Stages 1 + 4",
    "without_stages_2_3": "Without Stages 2 + 3",
    "without_stages_2_4": "Without Stages 2 + 4",
    "without_stages_3_4": "Without Stages 3 + 4",
    "without_stages_1_2_3": "Without Stages 1 + 2 + 3",
    "without_stages_1_3_4": "Without Stages 1 + 3 + 4",
    "without_stages_2_3_4": "Without Stages 2 + 3 + 4",
    "without_stages_1_2_3_4": "Without Stages 1 + 2 + 3 + 4",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--archive",
        type=Path,
        default=Path("Archive.zip"),
        help="ZIP archive containing <variant>/history.csv files",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("ablation_loss_curves_2x7.pdf"),
        help="Output PDF path",
    )
    parser.add_argument(
        "--preview",
        type=Path,
        default=None,
        help="Optional PNG preview path",
    )
    return parser.parse_args()


def load_histories(archive_path: Path) -> dict[str, pd.DataFrame]:
    if not archive_path.is_file():
        raise FileNotFoundError(f"Archive not found: {archive_path}")

    histories: dict[str, pd.DataFrame] = {}
    with zipfile.ZipFile(archive_path) as archive:
        for member in archive.namelist():
            parts = PurePosixPath(member).parts
            if (
                len(parts) == 2
                and parts[-1] == "history.csv"
                and parts[0] != "__MACOSX"
            ):
                variant = parts[0]
                with archive.open(member) as stream:
                    histories[variant] = pd.read_csv(io.BytesIO(stream.read()))

    missing = [name for name in PANEL_ORDER if name not in histories]
    unexpected = sorted(set(histories) - set(PANEL_ORDER))
    if missing or unexpected:
        raise ValueError(
            f"Archive histories do not match the expected 14 variants. "
            f"Missing={missing}; unexpected={unexpected}"
        )

    required_columns = {"epoch", "loss", "val_loss"}
    for variant, frame in histories.items():
        absent = required_columns - set(frame.columns)
        if absent:
            raise ValueError(f"{variant}/history.csv is missing columns: {sorted(absent)}")
        if frame[list(required_columns)].isna().any().any():
            raise ValueError(f"{variant}/history.csv contains missing loss data")
        if frame.empty:
            raise ValueError(f"{variant}/history.csv is empty")

    return histories


def configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
            "font.size": 14,
            "axes.titlesize": 18,
            "axes.titleweight": "bold",
            "axes.labelsize": 18,
            "axes.labelweight": "bold",
            "xtick.labelsize": 13,
            "ytick.labelsize": 13,
            "legend.fontsize": 13,
            "axes.linewidth": 1.0,
            "lines.linewidth": 1.8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def make_figure(histories: dict[str, pd.DataFrame]) -> plt.Figure:
    configure_style()
    figure, axes = plt.subplots(
        2,
        7,
        figsize=(31.5, 9.0),
        squeeze=False,
        sharex=True,
        sharey=True,
    )

    train_color = "#2F73E8"
    validation_color = "#E43D36"

    all_epochs = pd.concat(
        [histories[variant]["epoch"] for variant in PANEL_ORDER], ignore_index=True
    )
    all_losses = pd.concat(
        [
            histories[variant][column]
            for variant in PANEL_ORDER
            for column in ("loss", "val_loss")
        ],
        ignore_index=True,
    )
    epoch_tick_step = 50
    loss_tick_step = 1.0
    shared_epoch_min = 0.0 if float(all_epochs.min()) >= 0.0 else (
        math.floor(float(all_epochs.min()) / epoch_tick_step) * epoch_tick_step
    )
    shared_epoch_max = math.ceil(float(all_epochs.max()) / epoch_tick_step) * epoch_tick_step
    shared_loss_min = 0.0 if float(all_losses.min()) >= 0.0 else (
        math.floor(float(all_losses.min()) / loss_tick_step) * loss_tick_step
    )
    shared_loss_max = math.ceil(float(all_losses.max()) / loss_tick_step) * loss_tick_step
    shared_epoch_ticks = list(
        range(
            int(shared_epoch_min),
            int(shared_epoch_max) + epoch_tick_step,
            epoch_tick_step,
        )
    )
    shared_loss_ticks = [
        shared_loss_min + tick_index * loss_tick_step
        for tick_index in range(
            int(round((shared_loss_max - shared_loss_min) / loss_tick_step)) + 1
        )
    ]

    for panel_index, (axis, variant) in enumerate(zip(axes.flat, PANEL_ORDER)):
        frame = histories[variant].sort_values("epoch")
        epochs = frame["epoch"].to_numpy()
        marker_interval = max(1, math.ceil(len(frame) / 24))

        axis.plot(
            epochs,
            frame["loss"],
            color=train_color,
            marker="o",
            markersize=3.8,
            markevery=marker_interval,
            label="Training Loss",
        )
        axis.plot(
            epochs,
            frame["val_loss"],
            color=validation_color,
            marker="s",
            markersize=3.6,
            markevery=marker_interval,
            label="Validation Loss",
        )

        axis.set_xlim(shared_epoch_min, shared_epoch_max)
        axis.set_ylim(shared_loss_min, shared_loss_max)
        axis.set_xticks(shared_epoch_ticks)
        axis.set_yticks(shared_loss_ticks)
        stage_count = PANEL_TITLES[variant].count("+") + 1
        title_size = 17 if stage_count <= 2 else (16 if stage_count == 3 else 15)
        axis.set_title(PANEL_TITLES[variant], fontsize=title_size, pad=7)
        axis.grid(True, linestyle="--", linewidth=0.7, alpha=0.32)
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
        axis.tick_params(
            direction="out",
            length=4,
            width=0.9,
            labelbottom=True,
            labelleft=True,
        )

        if panel_index == 1:
            axis.legend(
                loc="upper right",
                frameon=True,
                borderpad=0.35,
                handlelength=1.8,
                handletextpad=0.5,
                labelspacing=0.3,
            )

    figure.supxlabel("Epoch", fontsize=20, fontweight="bold", y=0.018)
    figure.supylabel("Loss", fontsize=20, fontweight="bold", x=0.008)
    figure.subplots_adjust(
        left=0.032,
        right=0.995,
        bottom=0.105,
        top=0.955,
        hspace=0.38,
        wspace=0.24,
    )
    return figure


def main() -> None:
    args = parse_args()
    histories = load_histories(args.archive)
    figure = make_figure(histories)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, format="pdf", bbox_inches="tight", pad_inches=0.08)
    if args.preview is not None:
        args.preview.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(args.preview, dpi=170, bbox_inches="tight", pad_inches=0.08)
    plt.close(figure)
    print(f"Saved: {args.output.resolve()}")


if __name__ == "__main__":
    main()
