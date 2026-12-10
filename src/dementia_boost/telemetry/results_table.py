"""Results of many configurations side by side, one row per configuration.

A parameter study ranks configurations on validation, averaged over the folds
and seeds. Each row holds the configuration's fields, how many runs, seeds, and
folds it has, its weight counts, and per metric the mean with its seed interval
(`seed_interval`), the spread across seeds and across folds
(`spread_by_seed_and_fold`), and the runs that learned nothing usable
(`count_collapsed_runs`). Validation is always there and is the only sort key;
test columns, with the per-seed fold ensemble, are added only on request, for
the configurations a study has confirmed.

Column names are `<cohort>_<metric>_<statistic>`, with the cohort `val` or
`test`, for example `val_auc_mean`, `val_auc_low`, `val_auc_high`,
`val_auc_seed_std`, `val_auc_fold_std`, and `test_auc_ensemble`.
"""

from collections.abc import Callable, Mapping, Sequence
from typing import Any

from dementia_boost.core.identity import Paradigm
from dementia_boost.telemetry.catalog import CONFIGURATION_FIELDS, compact_labels
from dementia_boost.telemetry.report import REPORT_METRICS, require_cohort
from dementia_boost.telemetry.statistics import (
    complete_seeds,
    count_collapsed_runs,
    fold_ensemble,
    majority_class_accuracy,
    runs_by_fold,
    seed_interval,
    spread_by_seed_and_fold,
)

COHORTS: tuple[str, ...] = ("val", "test")
STATISTICS: tuple[str, ...] = ("mean", "low", "high", "seed_std", "fold_std")
COUNTS: tuple[str, ...] = ("single_class", "constant_output", "at_or_below_majority")
WEIGHT_COLUMNS: tuple[str, ...] = ("circuit_weights", "trainable_weights")
SPEC_COLUMNS: tuple[str, ...] = tuple(
    name for name in CONFIGURATION_FIELDS if name != "paradigm"
)

WeightCounter = Callable[[Mapping[str, Any]], Mapping[str, int | None]]


def table_columns(test: bool, metrics: Sequence[str] = REPORT_METRICS) -> list[str]:
    """Lists every column of the table, in order.

    Args:
        test: Whether the test columns are included.
        metrics: The metrics of the table.

    Returns:
        The identity and count columns, the weight counts, the statistics of
        each cohort and metric, the collapse counts of each cohort, and the
        configuration fields.
    """
    columns = ["config_id", "paradigm", "label", "runs", "seeds", "folds"]
    columns.extend(WEIGHT_COLUMNS)
    for cohort in COHORTS if test else COHORTS[:1]:
        for metric in metrics:
            columns.extend(f"{cohort}_{metric}_{name}" for name in STATISTICS)
            if cohort == "test":
                columns.append(f"test_{metric}_ensemble")
        columns.extend(f"{cohort}_{name}" for name in COUNTS)
    columns.extend(SPEC_COLUMNS)
    return columns


def _collapsed(payload: Mapping[str, Any]) -> dict[str, int]:
    """Counts a configuration's collapsed runs, each against its own fold.

    Args:
        payload: Results payload on one cohort.

    Returns:
        `single_class`, `constant_output`, and `at_or_below_majority`, summed
        over the folds.
    """
    totals = dict.fromkeys(COUNTS, 0)
    for runs in runs_by_fold(payload["individual_runs"]).values():
        counts = count_collapsed_runs(runs, majority_class_accuracy(runs))
        totals["single_class"] += counts["only_negative"] + counts["only_positive"]
        totals["constant_output"] += counts["constant_output"]
        totals["at_or_below_majority"] += counts["at_or_below_majority"]
    return totals


def _cohort_columns(
    cohort: str, payload: Mapping[str, Any], metrics: Sequence[str]
) -> dict[str, Any]:
    """Computes the columns of one cohort.

    Args:
        cohort: `val` or `test`.
        payload: The configuration's results on that cohort.
        metrics: The metrics of the table.

    Returns:
        The statistics of every metric and the collapse counts, and on test
        the fold ensemble's mean of every metric.
    """
    interval = seed_interval(payload, metrics)
    spread = spread_by_seed_and_fold(payload["individual_runs"], metrics)
    columns: dict[str, Any] = {}
    ensemble = fold_ensemble(payload, metrics) if cohort == "test" else None
    for metric in metrics:
        low, high = interval[metric]["interval"]
        columns[f"{cohort}_{metric}_mean"] = interval[metric]["mean"]
        columns[f"{cohort}_{metric}_low"] = low
        columns[f"{cohort}_{metric}_high"] = high
        columns[f"{cohort}_{metric}_seed_std"] = spread[metric]["seed_std"]
        columns[f"{cohort}_{metric}_fold_std"] = spread[metric]["fold_std"]
        if ensemble is not None:
            columns[f"test_{metric}_ensemble"] = ensemble[metric]["mean"]
    columns.update(
        {f"{cohort}_{name}": value for name, value in _collapsed(payload).items()}
    )
    return columns


def results_rows(
    val_results: Mapping[str, Mapping[str, Any]],
    test_results: Mapping[str, Mapping[str, Any]] | None = None,
    weight_counts: WeightCounter | None = None,
    metrics: Sequence[str] = REPORT_METRICS,
) -> list[dict[str, Any]]:
    """Builds one row per configuration.

    Args:
        val_results: Mapping of `config_id` to its validation results.
        test_results: Mapping of the same `config_id`s to their test results,
            to add the test columns; None for validation only.
        weight_counts: Counts a configuration's weights from its spec (for
            example `models.weight_counts.weight_counts`); None leaves the
            weight columns empty.
        metrics: The metrics of the table.

    Returns:
        The rows, in the order of `val_results`; `label` names each
        configuration by the fields that vary in the selection.

    Raises:
        ValueError: If a validation payload is not marked `val`, test results
            are missing for a configuration or not marked `test`, or a seed
            lacks a fold on test.
    """
    for configuration, payload in val_results.items():
        require_cohort(configuration, payload, "val")
    if test_results is not None:
        missing = sorted(set(val_results) - set(test_results))
        if missing:
            raise ValueError(f"Configurations {missing} have no test results.")
        for configuration in val_results:
            require_cohort(configuration, test_results[configuration], "test")

    specs = {
        configuration: payload["configuration"]["spec"]
        for configuration, payload in val_results.items()
    }
    labels = compact_labels(specs)
    rows = []
    for configuration, payload in val_results.items():
        spec = specs[configuration]
        runs = payload["individual_runs"]
        counts = weight_counts(spec) if weight_counts is not None else {}
        row: dict[str, Any] = {
            "config_id": configuration,
            "paradigm": Paradigm(spec["paradigm"]).value,
            "label": labels[configuration],
            "runs": len(runs),
            "seeds": len(complete_seeds(payload)),
            "folds": len(runs_by_fold(runs)),
            **{name: counts.get(name) for name in WEIGHT_COLUMNS},
            **_cohort_columns("val", payload, metrics),
        }
        if test_results is not None:
            row.update(_cohort_columns("test", test_results[configuration], metrics))
        row.update({name: spec.get(name) for name in SPEC_COLUMNS})
        rows.append(row)
    return rows


def rank_rows(rows: Sequence[Mapping[str, Any]], metric: str) -> list[dict[str, Any]]:
    """Sorts rows by a validation metric, best first.

    Test values never order the table: ranking uses validation only.

    Args:
        rows: Rows from `results_rows`.
        metric: The ranking metric (higher is better), one of the table's.

    Returns:
        The rows sorted by `val_<metric>_mean` descending, then `config_id`.

    Raises:
        ValueError: If the rows have no validation mean of the metric.
    """
    key = f"val_{metric}_mean"
    if rows and key not in rows[0]:
        raise ValueError(f"Cannot rank on {metric!r}: the table has no {key}.")
    return sorted(
        (dict(row) for row in rows), key=lambda row: (-row[key], row["config_id"])
    )


def format_markdown(
    rows: Sequence[Mapping[str, Any]],
    metrics: Sequence[str],
    ranking: str,
    test: bool,
) -> str:
    """Renders the rows as a Markdown table.

    Shows the configuration and its label, per metric the mean with its seed
    interval, the seed and fold spreads of the ranking metric, the runs, the
    single-class runs, and the weight counts; with `test`, the test mean and
    interval of each metric and the fold ensemble of the ranking metric.

    Args:
        rows: Rows from `results_rows`, in display order.
        metrics: The metrics to show.
        ranking: The ranking metric.
        test: Whether to show the test columns.

    Returns:
        The table, or a message when there are no rows.
    """
    if not rows:
        return "No configurations with results."

    def cell(row: Mapping[str, Any], cohort: str, metric: str) -> str:
        """Formats a mean with its interval."""
        prefix = f"{cohort}_{metric}"
        return (
            f"{row[f'{prefix}_mean']:.3f} "
            f"[{row[f'{prefix}_low']:.3f}, {row[f'{prefix}_high']:.3f}]"
        )

    def count(value: int | None) -> str:
        """Formats a weight count, empty when it does not apply."""
        return "" if value is None else str(value)

    header = ["config_id", "label", "runs", "seeds", "folds"]
    header += [f"val {metric}" for metric in metrics]
    header += [f"val {ranking} seed sd", f"val {ranking} fold sd", "val single class"]
    if test:
        header += [f"test {metric}" for metric in metrics]
        header += [f"test {ranking} ensemble", "test single class"]
    header += ["circuit weights", "trainable weights"]

    lines = ["| " + " | ".join(header) + " |", "|" + " :-- |" * len(header)]
    for row in rows:
        cells = [
            row["config_id"],
            row["label"],
            str(row["runs"]),
            str(row["seeds"]),
            str(row["folds"]),
        ]
        cells += [cell(row, "val", metric) for metric in metrics]
        cells += [
            f"{row[f'val_{ranking}_seed_std']:.3f}",
            f"{row[f'val_{ranking}_fold_std']:.3f}",
            str(row["val_single_class"]),
        ]
        if test:
            cells += [cell(row, "test", metric) for metric in metrics]
            cells += [
                f"{row[f'test_{ranking}_ensemble']:.3f}",
                str(row["test_single_class"]),
            ]
        cells += [count(row["circuit_weights"]), count(row["trainable_weights"])]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)
