"""Which figures a parameter study gets, and the data each one draws.

`plot_study` reads the results of many configurations (one study, or any
selection) and asks a `StudyVisualizer` for every figure that applies:

- for every configuration, of any paradigm, its metric by seed and fold, on
  one colour scale for the whole selection, with each fold's selected
  backbone outlined for a baseline;
- a heatmap of the metric over qubits and layers, one panel per combination of
  the other varying fields, where a panel has at least two cells;
- the metric against the circuit's learning rate (`quantum_lr`, or `lr` when
  the circuit shares it) and against the circuit's weight count, one line per
  combination of the other varying fields, where a line has two points or more;
- the Ansatz by re-uploading dot plot, one panel per combination of the other
  varying fields (the embedding first), with the seed values behind each mean.

`plot_comparison` draws a batch comparison written by
`compare_configurations.py --reference`: the paired differences of every
candidate, and with `--patients` the bootstrap distribution of each
candidate's patient-level difference.

Validation is drawn by default; test figures are drawn only when test results
are given, with `_test` in their file names. Every number comes from
`telemetry` (`results_rows`, `seed_means`, `fold_seed_matrix`, the backbone
selection, the comparison file); nothing here computes a statistic.
"""

from collections.abc import Callable, Collection, Mapping
from typing import Any

import numpy as np

from dementia_boost.core.identity import Paradigm
from dementia_boost.telemetry.catalog import compact_label, varying_fields
from dementia_boost.telemetry.results_table import WeightCounter, results_rows
from dementia_boost.telemetry.selection import select_best_run
from dementia_boost.telemetry.statistics import (
    fold_seed_matrix,
    runs_by_fold,
    seed_means,
    seeds_of_runs,
)
from dementia_boost.viz.study_visualizer import (
    Difference,
    DotPanel,
    Estimate,
    FoldSeedGrid,
    HeatmapPanel,
    Series,
    StudyVisualizer,
)

COHORT_NAMES: dict[str, str] = {"val": "validation", "test": "test"}
GRID_FIELDS: tuple[str, str] = ("n_qubits", "n_layers")
DOT_FIELDS: tuple[str, str] = ("ansatz", "reupload")


def _circuit_lr(row: Mapping[str, Any]) -> float:
    """The rate the circuit weights train at: `quantum_lr`, or else `lr`."""
    return row["quantum_lr"] if row["quantum_lr"] is not None else row["lr"]


X_AXES: dict[str, tuple[str, bool, frozenset[str], Callable[[Mapping], Any]]] = {
    "circuit_lr": (
        "Circuit learning rate",
        True,
        frozenset({"quantum_lr", "lr"}),
        _circuit_lr,
    ),
    "circuit_weights": (
        "Circuit weights",
        False,
        frozenset(GRID_FIELDS),
        lambda row: row["circuit_weights"],
    ),
}
"""Per x axis: its label, whether it is logarithmic, the fields it is drawn
from (not used to split the lines), and how to read it from a row."""


def _ansatz_order(names: Collection[str]) -> tuple[str, ...]:
    """Orders Ansätze with the base paper's first, then by name."""
    return tuple(sorted(names, key=lambda name: (name != "paper", name)))


def _groups(
    rows: list[dict[str, Any]], fields: list[str]
) -> dict[tuple, list[dict[str, Any]]]:
    """Groups rows by their values of the given fields, in row order."""
    groups: dict[tuple, list[dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault(tuple(row[name] for name in fields), []).append(row)
    return groups


def _title(spec: Mapping[str, Any], fields: list[str]) -> str:
    """Names what a panel or line holds fixed."""
    return compact_label(spec, fields) if fields else "all configurations"


def plot_study(
    val_results: Mapping[str, Mapping[str, Any]],
    visualizer: StudyVisualizer,
    metric: str = "auc",
    test_results: Mapping[str, Mapping[str, Any]] | None = None,
    weight_counts: WeightCounter | None = None,
) -> list[str]:
    """Draws every figure that applies to a selection of configurations.

    Every configuration gets its fold by seed grid; the other figures draw
    only the quantum configurations, since the others have no circuit.

    Args:
        val_results: Mapping of `config_id` to its validation results.
        visualizer: Draws the figures.
        metric: The metric drawn.
        test_results: The same configurations' test results, to draw the
            test figures too; None for validation only.
        weight_counts: Counts a configuration's weights from its spec, for
            the weight axis; None leaves that figure out.

    Returns:
        The file names of the figures drawn.
    """
    drawn = _plot_fold_seed_grids(val_results, visualizer, metric, test_results)
    quantum = {
        configuration: payload
        for configuration, payload in val_results.items()
        if payload["configuration"]["spec"]["paradigm"] == Paradigm.QISKIT_QTL
    }
    if not quantum:
        return drawn
    rows = results_rows(
        quantum,
        {c: test_results[c] for c in quantum} if test_results is not None else None,
        weight_counts,
        (metric,),
    )
    specs = {c: payload["configuration"]["spec"] for c, payload in quantum.items()}
    varying = varying_fields(list(specs.values()))
    cohorts = {"val": quantum}
    if test_results is not None:
        cohorts["test"] = {c: test_results[c] for c in quantum}

    for cohort, payloads in cohorts.items():
        suffix = "" if cohort == "val" else "_test"
        estimates = {
            row["config_id"]: Estimate(
                mean=row[f"{cohort}_{metric}_mean"],
                low=row[f"{cohort}_{metric}_low"],
                high=row[f"{cohort}_{metric}_high"],
                fold_std=row[f"{cohort}_{metric}_fold_std"],
                seeds=tuple(
                    values[metric]
                    for values in seed_means(
                        payloads[row["config_id"]], (metric,)
                    ).values()
                ),
            )
            for row in rows
        }
        name = COHORT_NAMES[cohort]

        panels = _heatmap_panels(rows, specs, varying, estimates)
        if panels:
            filename = f"heatmap_{metric}{suffix}.png"
            visualizer.plot_heatmaps(panels, metric, name, filename)
            drawn.append(filename)

        for axis, (x_name, log_x, sources, read) in X_AXES.items():
            if axis == "circuit_weights" and weight_counts is None:
                continue
            series = _series(rows, specs, varying, estimates, sources, read)
            if series:
                filename = f"{metric}_against_{axis}{suffix}.png"
                visualizer.plot_metric_against(
                    series, x_name, log_x, metric, name, filename
                )
                drawn.append(filename)

        dots = _dot_panels(rows, specs, varying, estimates)
        if dots:
            filename = f"ansatz_{metric}{suffix}.png"
            visualizer.plot_grouped_dots(dots, metric, name, filename)
            drawn.append(filename)
    return drawn


def _plot_fold_seed_grids(
    val_results: Mapping[str, Mapping[str, Any]],
    visualizer: StudyVisualizer,
    metric: str,
    test_results: Mapping[str, Mapping[str, Any]] | None,
) -> list[str]:
    """Draws every configuration's fold by seed grid, per cohort.

    The colour scale spans every configuration of the cohort. A baseline's
    selected backbones are read from its validation results, also on the test
    grid, since a backbone is never chosen on test.

    Returns:
        The file names of the figures drawn.
    """
    marked = {
        configuration: _selected_backbones(payload)
        for configuration, payload in val_results.items()
        if payload["configuration"]["spec"]["paradigm"] == Paradigm.BASELINE
    }
    cohorts = {"val": val_results}
    if test_results is not None:
        cohorts["test"] = {c: test_results[c] for c in val_results}

    drawn: list[str] = []
    for cohort, payloads in cohorts.items():
        suffix = "" if cohort == "val" else "_test"
        grids = {}
        for configuration, payload in payloads.items():
            matrix = fold_seed_matrix(payload, metric)
            grids[configuration] = FoldSeedGrid(
                title=payload["configuration"]["label"],
                seeds=tuple(matrix["seeds"]),
                folds=tuple(matrix["folds"]),
                values=matrix["values"],
                seed_means=matrix["seed_means"],
                fold_means=matrix["fold_means"],
                marked=marked.get(configuration, frozenset()),
                marked_name="selected backbone" if configuration in marked else "",
            )
        if not grids:
            continue
        scale = (
            min(float(np.nanmin(grid.values)) for grid in grids.values()),
            max(float(np.nanmax(grid.values)) for grid in grids.values()),
        )
        for configuration, grid in grids.items():
            paradigm = payloads[configuration]["configuration"]["spec"]["paradigm"]
            filename = f"fold_seed_{metric}_{paradigm}_{configuration}{suffix}.png"
            visualizer.plot_fold_seed_grid(
                grid, scale, metric, COHORT_NAMES[cohort], filename
            )
            drawn.append(filename)
    return drawn


def _selected_backbones(payload: Mapping[str, Any]) -> frozenset[tuple[int, int]]:
    """The `(seed, fold)` of each fold's backbone, chosen on validation."""
    seed_of = seeds_of_runs(payload)
    return frozenset(
        (seed_of[select_best_run(runs)], fold)
        for fold, runs in runs_by_fold(payload["individual_runs"]).items()
        if fold is not None
    )


def _heatmap_panels(
    rows: list[dict[str, Any]],
    specs: Mapping[str, Mapping[str, Any]],
    varying: list[str],
    estimates: Mapping[str, Estimate],
) -> list[HeatmapPanel]:
    """Builds one qubits-by-layers grid per combination of the other fields."""
    if not set(GRID_FIELDS) & set(varying):
        return []
    others = [name for name in varying if name not in GRID_FIELDS]
    panels = []
    for members in _groups(rows, others).values():
        if len(members) < 2:
            continue
        panels.append(
            HeatmapPanel(
                title=_title(specs[members[0]["config_id"]], others),
                qubits=tuple(sorted({row["n_qubits"] for row in members})),
                layers=tuple(sorted({row["n_layers"] for row in members})),
                cells={
                    (row["n_qubits"], row["n_layers"]): estimates[row["config_id"]]
                    for row in members
                },
            )
        )
    return panels


def _series(
    rows: list[dict[str, Any]],
    specs: Mapping[str, Mapping[str, Any]],
    varying: list[str],
    estimates: Mapping[str, Estimate],
    sources: frozenset[str],
    read: Callable[[Mapping], Any],
) -> list[Series]:
    """Builds one line per combination of the fields the x axis is not read from."""
    others = [name for name in varying if name not in sources]
    lines = []
    for members in _groups(rows, others).values():
        points = sorted(
            ((float(read(row)), estimates[row["config_id"]]) for row in members),
            key=lambda point: point[0],
        )
        if len({x for x, _ in points}) < 2:
            continue
        lines.append(
            Series(
                label=_title(specs[members[0]["config_id"]], others),
                points=tuple(points),
            )
        )
    return lines


def _dot_panels(
    rows: list[dict[str, Any]],
    specs: Mapping[str, Mapping[str, Any]],
    varying: list[str],
    estimates: Mapping[str, Estimate],
) -> list[DotPanel]:
    """Builds one Ansatz by re-uploading panel per combination of the others."""
    if not set(DOT_FIELDS) & set(varying):
        return []
    others = [name for name in varying if name not in DOT_FIELDS]
    others.sort(key=lambda name: name != "embedding")
    panels = []
    for members in _groups(rows, others).values():
        if len(members) < 2:
            continue
        cells = {
            (row["ansatz"] or "paper", bool(row["reupload"])): estimates[
                row["config_id"]
            ]
            for row in members
        }
        panels.append(
            DotPanel(
                title=_title(specs[members[0]["config_id"]], others),
                ansatze=_ansatz_order({ansatz for ansatz, _ in cells}),
                cells=cells,
            )
        )
    return panels


def plot_comparison(
    comparison: Mapping[str, Any],
    visualizer: StudyVisualizer,
    metric: str = "auc",
) -> list[str]:
    """Draws a batch comparison against a reference.

    Args:
        comparison: The JSON file `compare_configurations.py --reference`
            writes: `reference`, `labels`, and per cohort the result of
            `compare_with_reference`, with `patients` when it was asked for.
        visualizer: Draws the figures.
        metric: The metric drawn.

    Returns:
        The file names of the figures drawn.
    """
    labels = comparison["labels"]
    reference = labels[comparison["reference"]]
    drawn: list[str] = []
    for cohort in ("val", "test"):
        if cohort not in comparison:
            continue
        result = comparison[cohort]
        suffix = "" if cohort == "val" else "_test"
        name = COHORT_NAMES[cohort]
        rows = sorted(
            (
                Difference(
                    label=labels[configuration],
                    values=tuple(compared["metrics"][metric]["differences"]),
                    estimate=compared["metrics"][metric]["hodges_lehmann"],
                    low=compared["metrics"][metric]["interval"][0],
                    high=compared["metrics"][metric]["interval"][1],
                )
                for configuration, compared in result["candidates"].items()
            ),
            key=lambda row: (-row.estimate, row.label),
        )
        filename = f"paired_{metric}{suffix}.png"
        visualizer.plot_paired_differences(rows, reference, metric, name, filename)
        drawn.append(filename)

        patients = result.get("patients")
        if patients and all(
            "resamples" in entry["difference"][metric] for entry in patients.values()
        ):
            order = {row.label: position for position, row in enumerate(rows)}
            bootstrap = sorted(
                (
                    (
                        labels[configuration],
                        entry["difference"][metric]["resamples"],
                        entry["difference"][metric]["value"],
                        *entry["difference"][metric]["interval"],
                    )
                    for configuration, entry in patients.items()
                ),
                key=lambda item: order[item[0]],
            )
            filename = f"patients_{metric}{suffix}.png"
            visualizer.plot_bootstrap_differences(
                bootstrap, reference, metric, name, filename
            )
            drawn.append(filename)
    return drawn
