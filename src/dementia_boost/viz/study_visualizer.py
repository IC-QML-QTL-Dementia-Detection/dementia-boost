"""Figures of a parameter study, drawn from data prepared by `study_plots`.

`StudyVisualizer` only draws: every value it shows (means, seed intervals,
fold spreads, seed values, paired differences, bootstrap resamples) is computed
in `telemetry` and handed over in the small records below. Each figure states
the cohort in its title, and the series of a figure keep the colour and marker
of their position, so a figure reads the same in grey or for colour-blind
readers.
"""

import math
import os
from collections.abc import Sequence
from dataclasses import dataclass, field

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

from dementia_boost.viz.display_names import METRIC_NAMES

PALETTE = "colorblind"
MARKERS: tuple[str, ...] = ("o", "s", "^", "D", "v", "P", "X", "*")
REFERENCE_COLOR = "0.45"
SEED_OFFSET = 0.06
"""How far the seed points sit beside their interval bar, so the bar does
not hide them."""
ANNOTATED_SEEDS = 30
"""Most seed rows a fold by seed grid writes its values in; above it the cells
are too small to read, and only the fold means are written."""
LABELLED_SEEDS = 40
"""Most seed rows that each get a tick label; above it every fifth does."""


@dataclass(frozen=True)
class Estimate:
    """A configuration's mean with its seed interval and fold spread.

    Attributes:
        mean: Mean over the seeds, each averaged over its folds.
        low: Lower end of the seed interval.
        high: Upper end of the seed interval.
        fold_std: Standard deviation of the fold means.
        seeds: The fold-averaged value of every seed.
    """

    mean: float
    low: float
    high: float
    fold_std: float = 0.0
    seeds: tuple[float, ...] = ()


@dataclass(frozen=True)
class HeatmapPanel:
    """One grid of qubits by layers.

    Attributes:
        title: What the panel holds fixed (its other varying fields).
        qubits: Row values, ascending.
        layers: Column values, ascending.
        cells: Estimate of each `(n_qubits, n_layers)` cell that ran.
    """

    title: str
    qubits: tuple[int, ...]
    layers: tuple[int, ...]
    cells: dict[tuple[int, int], Estimate]


@dataclass(frozen=True)
class Series:
    """One line of a metric against a numeric field.

    Attributes:
        label: What the series holds fixed.
        points: `(x, estimate)` pairs, x ascending.
    """

    label: str
    points: tuple[tuple[float, Estimate], ...]


@dataclass(frozen=True)
class DotPanel:
    """One group of the Ansatz by re-uploading dot plot.

    Attributes:
        title: What the panel holds fixed (the embedding, and any other
            varying field).
        ansatze: The Ansätze on the x axis, in order.
        cells: Estimate per `(ansatz, reupload)`.
    """

    title: str
    ansatze: tuple[str, ...]
    cells: dict[tuple[str, bool], Estimate] = field(default_factory=dict)


@dataclass(frozen=True)
class FoldSeedGrid:
    """One configuration's metric for every seed and fold.

    Attributes:
        title: The configuration.
        seeds: Row values, ascending.
        folds: Column values, ascending.
        values: Array of seeds by folds, NaN where a run is missing.
        seed_means: Each seed's mean over its folds, NaN for a seed missing a
            fold.
        fold_means: Each fold's mean over its seeds.
        marked: `(seed, fold)` cells to outline, such as each fold's
            selected backbone.
        marked_name: What the outlined cells are, named in the title.
    """

    title: str
    seeds: tuple[int, ...]
    folds: tuple[int, ...]
    values: np.ndarray
    seed_means: np.ndarray
    fold_means: np.ndarray
    marked: frozenset[tuple[int, int]] = frozenset()
    marked_name: str = ""


@dataclass(frozen=True)
class Difference:
    """The paired differences of one candidate against the reference.

    Attributes:
        label: The candidate.
        values: One difference per paired seed.
        estimate: The Hodges-Lehmann estimate.
        low: Lower end of its interval.
        high: Upper end of its interval.
    """

    label: str
    values: tuple[float, ...]
    estimate: float
    low: float
    high: float


class StudyVisualizer:
    """Draws the figures of a parameter study.

    Attributes:
        output_dir: Directory the figures are written to.
        vector_formats: Extra vector formats (`svg`, `pdf`) written next to
            each PNG.
    """

    PNG_DPI: int = 300

    def __init__(self, output_dir: str, vector_formats: Sequence[str] = ()) -> None:
        """Initializes the visualizer and creates the output directory.

        Args:
            output_dir: Directory the figures are written to.
            vector_formats: Vector formats to write besides the PNG.
        """
        self.output_dir = output_dir
        self.vector_formats = tuple(vector_formats)
        os.makedirs(output_dir, exist_ok=True)
        sns.set_theme(style="whitegrid")

    def _save(self, fig: Figure, filename: str) -> None:
        """Writes a figure as a PNG and in every requested vector format."""
        path = os.path.join(self.output_dir, filename)
        fig.savefig(path, dpi=self.PNG_DPI, bbox_inches="tight")
        stem = os.path.splitext(path)[0]
        for extension in self.vector_formats:
            fig.savefig(f"{stem}.{extension}", bbox_inches="tight")
        plt.close(fig)

    @staticmethod
    def _panels(
        count: int, width: float, height: float, share_x: bool = False
    ) -> tuple[Figure, list[Axes]]:
        """Creates a row-major grid of at most three panels per row."""
        columns = min(count, 3)
        rows = math.ceil(count / columns)
        fig, axes = plt.subplots(
            rows,
            columns,
            figsize=(width * columns, height * rows),
            squeeze=False,
            sharex=share_x,
        )
        flat = list(axes.flat)
        for unused in flat[count:]:
            unused.set_visible(False)
        return fig, flat[:count]

    def plot_heatmaps(
        self,
        panels: Sequence[HeatmapPanel],
        metric: str,
        cohort: str,
        filename: str,
    ) -> None:
        """Draws the metric over qubits and layers, one grid per panel.

        Each cell shows the mean and, below it, the seed interval; cells that
        did not run stay blank. One colour scale, a single hue from light to
        dark, is shared by every panel.

        Args:
            panels: The grids.
            metric: The metric drawn.
            cohort: The cohort, named in the title.
            filename: Name of the PNG file.
        """
        means = [cell.mean for panel in panels for cell in panel.cells.values()]
        low, high = min(means), max(means)
        fig, axes = self._panels(len(panels), 4.2, 3.6)
        for ax, panel in zip(axes, panels, strict=True):
            grid = np.full((len(panel.qubits), len(panel.layers)), np.nan)
            notes = np.full(grid.shape, "", dtype=object)
            for (qubits, layers), cell in panel.cells.items():
                row, column = panel.qubits.index(qubits), panel.layers.index(layers)
                grid[row, column] = cell.mean
                notes[row, column] = (
                    f"{cell.mean:.3f}\n[{cell.low:.2f}, {cell.high:.2f}]"
                )
            sns.heatmap(
                grid,
                annot=notes,
                fmt="",
                cmap="Blues",
                vmin=low,
                vmax=high,
                xticklabels=[str(layers) for layers in panel.layers],
                yticklabels=[str(qubits) for qubits in panel.qubits],
                cbar_kws={"label": METRIC_NAMES.get(metric, metric)},
                linewidths=2,
                linecolor="white",
                annot_kws={"fontsize": 8},
                ax=ax,
            )
            ax.grid(False)
            ax.set_xlabel("Layers")
            ax.set_ylabel("Qubits")
            ax.set_title(panel.title, fontsize=9)
        fig.suptitle(
            f"{METRIC_NAMES.get(metric, metric)} over qubits and layers, mean "
            f"[95% seed interval] ({cohort} cohort)"
        )
        fig.tight_layout()
        self._save(fig, filename)

    def plot_fold_seed_grid(
        self,
        grid: FoldSeedGrid,
        scale: tuple[float, float],
        metric: str,
        cohort: str,
        filename: str,
    ) -> None:
        """Draws one configuration's metric for every seed and fold.

        A heatmap with one row per seed and one column per fold, a column of
        seed means on its right, and a row of fold means below it; missing
        runs stay blank and the marked cells are outlined. The colour scale is
        given, so the grids of one selection can be compared.

        Args:
            grid: The configuration's values.
            scale: The colour scale's lower and upper ends.
            metric: The metric drawn.
            cohort: The cohort, named in the title.
            filename: Name of the PNG file.
        """
        n_seeds, n_folds = grid.values.shape
        annotate = n_seeds <= ANNOTATED_SEEDS
        step = 1 if n_seeds <= LABELLED_SEEDS else 5
        style = {
            "cmap": "Blues",
            "vmin": scale[0],
            "vmax": scale[1],
            "linewidths": 0.5,
            "linecolor": "white",
            "fmt": ".2f",
            "annot_kws": {"fontsize": 7},
        }
        fig = plt.figure(figsize=(0.9 * n_folds + 3.2, 0.22 * n_seeds + 2.4))
        layout = fig.add_gridspec(
            2,
            3,
            width_ratios=[n_folds, 1, 0.3],
            height_ratios=[n_seeds, max(1.5, 0.05 * n_seeds)],
            wspace=0.06,
            hspace=0.04,
        )
        ax = fig.add_subplot(layout[0, 0])
        seed_ax = fig.add_subplot(layout[0, 1])
        fold_ax = fig.add_subplot(layout[1, 0])
        sns.heatmap(
            grid.values,
            ax=ax,
            cbar_ax=fig.add_subplot(layout[:, 2]),
            cbar_kws={"label": METRIC_NAMES.get(metric, metric)},
            annot=annotate,
            xticklabels=False,
            yticklabels=[
                str(seed) if row % step == 0 else ""
                for row, seed in enumerate(grid.seeds)
            ],
            **style,
        )
        sns.heatmap(
            grid.seed_means[:, None],
            ax=seed_ax,
            cbar=False,
            annot=annotate,
            xticklabels=["seed\nmean"],
            yticklabels=False,
            **style,
        )
        sns.heatmap(
            grid.fold_means[None, :],
            ax=fold_ax,
            cbar=False,
            annot=True,
            xticklabels=[f"fold {fold}" for fold in grid.folds],
            yticklabels=["fold mean"],
            **style,
        )
        for seed, fold in grid.marked:
            ax.add_patch(
                Rectangle(
                    (grid.folds.index(fold), grid.seeds.index(seed)),
                    1,
                    1,
                    fill=False,
                    edgecolor="black",
                    linewidth=2,
                )
            )
        for panel in (ax, seed_ax, fold_ax):
            panel.grid(False)
        ax.set_ylabel("Seed")
        fold_ax.tick_params(axis="y", rotation=0)
        outlined = f"\noutlined: {grid.marked_name}" if grid.marked else ""
        ax.set_title(
            f"{METRIC_NAMES.get(metric, metric)} by seed and fold ({cohort} "
            f"cohort)\n{grid.title}{outlined}",
            fontsize=10,
        )
        self._save(fig, filename)

    def plot_metric_against(
        self,
        series: Sequence[Series],
        x_name: str,
        log_x: bool,
        metric: str,
        cohort: str,
        filename: str,
    ) -> None:
        """Draws the metric against a numeric field, one line per series.

        Each point is the mean with its seed interval as an error bar.

        Args:
            series: The lines.
            x_name: Label of the x axis.
            log_x: Whether the x axis is logarithmic.
            metric: The metric drawn.
            cohort: The cohort, named in the title.
            filename: Name of the PNG file.
        """
        colors = sns.color_palette(PALETTE, n_colors=max(len(series), 1))
        fig, ax = plt.subplots(figsize=(8, 5))
        for index, line in enumerate(series):
            xs = [x for x, _ in line.points]
            estimates = [estimate for _, estimate in line.points]
            mean = np.array([e.mean for e in estimates])
            ax.errorbar(
                xs,
                mean,
                yerr=[
                    mean - np.array([e.low for e in estimates]),
                    np.array([e.high for e in estimates]) - mean,
                ],
                color=colors[index],
                marker=MARKERS[index % len(MARKERS)],
                markersize=7,
                linewidth=2,
                capsize=3,
                label=line.label,
            )
        if log_x:
            ax.set_xscale("log")
        ax.set_xlabel(x_name)
        ax.set_ylabel(METRIC_NAMES.get(metric, metric))
        ax.set_title(
            f"{METRIC_NAMES.get(metric, metric)} against {x_name.lower()}, mean "
            f"and 95% seed interval ({cohort} cohort)"
        )
        if len(series) > 1:
            ax.legend(fontsize="small", loc="upper left", bbox_to_anchor=(1.02, 1))
        self._save(fig, filename)

    def plot_grouped_dots(
        self,
        panels: Sequence[DotPanel],
        metric: str,
        cohort: str,
        filename: str,
    ) -> None:
        """Draws each Ansatz with and without re-uploading, one panel per group.

        Each cell shows its seed values as small points, its mean as a large
        marker, its seed interval as a thick bar, and the mean plus or minus
        the fold spread as a thin bar.

        Args:
            panels: The groups.
            metric: The metric drawn.
            cohort: The cohort, named in the title.
            filename: Name of the PNG file.
        """
        colors = sns.color_palette(PALETTE, n_colors=2)
        fig, axes = self._panels(len(panels), 5.5, 4.2)
        for ax, panel in zip(axes, panels, strict=True):
            for side, reupload in enumerate((False, True)):
                offset = -0.15 if side == 0 else 0.15
                for position, ansatz in enumerate(panel.ansatze):
                    cell = panel.cells.get((ansatz, reupload))
                    if cell is None:
                        continue
                    x = position + offset
                    ax.scatter(
                        [x - SEED_OFFSET] * len(cell.seeds),
                        cell.seeds,
                        s=16,
                        color=colors[side],
                        alpha=0.6,
                        linewidths=0,
                    )
                    ax.vlines(
                        x,
                        cell.mean - cell.fold_std,
                        cell.mean + cell.fold_std,
                        color=colors[side],
                        linewidth=1,
                    )
                    ax.vlines(x, cell.low, cell.high, color=colors[side], linewidth=4)
                    ax.plot(
                        x,
                        cell.mean,
                        marker=MARKERS[side],
                        linestyle="none",
                        markersize=8,
                        color=colors[side],
                        markeredgecolor="white",
                        label=("re-uploading" if reupload else "single upload")
                        if position == 0
                        else None,
                    )
            ax.set_xticks(range(len(panel.ansatze)))
            ax.set_xticklabels(panel.ansatze, rotation=30, ha="right", fontsize=8)
            ax.set_xlim(-0.6, len(panel.ansatze) - 0.4)
            ax.set_ylabel(METRIC_NAMES.get(metric, metric))
            ax.set_title(panel.title, fontsize=9)
            ax.legend(fontsize="small")
        fig.suptitle(
            f"{METRIC_NAMES.get(metric, metric)} by Ansatz: seeds (points), mean, "
            f"95% seed interval (thick), mean ± fold std (thin) ({cohort} cohort)"
        )
        fig.tight_layout()
        self._save(fig, filename)

    def plot_paired_differences(
        self,
        rows: Sequence[Difference],
        reference: str,
        metric: str,
        cohort: str,
        filename: str,
    ) -> None:
        """Draws each candidate's paired differences against the reference.

        One row per candidate: every seed's difference as a point, the
        Hodges-Lehmann estimate as a marker with its interval, and a line at
        zero.

        Args:
            rows: The candidates, top to bottom.
            reference: The reference's label.
            metric: The metric compared.
            cohort: The cohort, named in the title.
            filename: Name of the PNG file.
        """
        color = sns.color_palette(PALETTE, n_colors=1)[0]
        fig, ax = plt.subplots(figsize=(8, 0.5 * len(rows) + 1.5))
        for position, row in enumerate(rows):
            ax.scatter(
                row.values,
                [position - 2 * SEED_OFFSET] * len(row.values),
                s=16,
                color=color,
                alpha=0.6,
                linewidths=0,
            )
            ax.hlines(position, row.low, row.high, color=color, linewidth=4)
            ax.plot(row.estimate, position, "D", color=color, markeredgecolor="white")
        ax.axvline(0.0, color=REFERENCE_COLOR, linestyle="--", linewidth=1)
        ax.set_yticks(range(len(rows)))
        ax.set_yticklabels([row.label for row in rows], fontsize=8)
        ax.invert_yaxis()
        ax.set_xlabel(f"{METRIC_NAMES.get(metric, metric)}, candidate - reference")
        ax.set_title(
            f"Paired differences ({cohort} cohort): seeds (points), "
            f"Hodges-Lehmann and 95% interval\nagainst {reference}",
            fontsize=10,
        )
        self._save(fig, filename)

    def plot_bootstrap_differences(
        self,
        rows: Sequence[tuple[str, Sequence[float], float, float, float]],
        reference: str,
        metric: str,
        cohort: str,
        filename: str,
    ) -> None:
        """Draws each candidate's patient-bootstrap difference distribution.

        One panel per candidate: a histogram of the resampled differences,
        the value on all patients, its 95% interval, and a line at zero.

        Args:
            rows: Per candidate, its label, the resampled differences, the
                difference on all patients, and the interval's ends.
            reference: The reference's label.
            metric: The metric compared.
            cohort: The cohort, named in the title.
            filename: Name of the PNG file.
        """
        color = sns.color_palette(PALETTE, n_colors=1)[0]
        fig, axes = self._panels(len(rows), 4.2, 3.0, share_x=True)
        for ax, (label, resamples, value, low, high) in zip(axes, rows, strict=True):
            ax.hist(resamples, bins=40, color=color, alpha=0.6)
            ax.axvspan(low, high, color=color, alpha=0.12)
            ax.axvline(value, color=color, linewidth=2)
            ax.axvline(0.0, color=REFERENCE_COLOR, linestyle="--", linewidth=1)
            ax.set_title(label, fontsize=8)
            ax.set_xlabel(f"{METRIC_NAMES.get(metric, metric)} difference")
            ax.set_ylabel("Resamples")
            ax.xaxis.set_tick_params(labelbottom=True)
        fig.suptitle(
            f"Patient-level difference over patient resamples, value on all "
            f"patients and 95% interval ({cohort} cohort)\nagainst {reference}"
        )
        fig.tight_layout()
        self._save(fig, filename)
