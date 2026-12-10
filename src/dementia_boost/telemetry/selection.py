"""Model selection on validation metrics only.

Choosing a model with the test cohort, and then reporting that same cohort,
makes the reported numbers optimistic. Everything here reads validation
metrics: `select_best_validation_run` refuses any results file that was not computed
on the validation cohort.
"""

import json
import os
from collections.abc import Mapping, Sequence
from typing import Any

from dementia_boost.core.identity import Paradigm, RunSpec
from dementia_boost.core.layout import ResultsLayout
from dementia_boost.telemetry.run_listing import load_runs
from dementia_boost.telemetry.statistics import seed_means

RANKING_METRICS = ("auc", "f1_score", "log_loss")
VALIDATION_COHORT = "val"


def select_best_run(runs: Sequence[Mapping[str, Any]]) -> str:
    """Picks the best run by validation metrics.

    Runs are ranked by AUC-ROC (threshold-free, and the least sensitive to class
    balance on a small cohort), then F1-score, then lowest log loss. A complete
    tie is resolved by the smallest run ID, so the result never depends on the
    order of `runs`. Only the three ranking metrics are read.

    Args:
        runs: Per-run validation metrics, each with `run_id`, `auc`, `f1_score`,
            and `log_loss`.

    Returns:
        The run ID of the best run.

    Raises:
        ValueError: If `runs` is empty or a run lacks a ranking metric.
    """
    if not runs:
        raise ValueError("No runs to select from.")

    for run in runs:
        missing = [name for name in RANKING_METRICS if name not in run]
        if missing:
            raise ValueError(
                f"Run {run.get('run_id')!r} lacks validation metrics: {missing}"
            )

    best = min(
        runs,
        key=lambda run: (
            -float(run["auc"]),
            -float(run["f1_score"]),
            float(run["log_loss"]),
            str(run["run_id"]),
        ),
    )
    return str(best["run_id"])


def select_best_seed(payload: Mapping[str, Any]) -> int:
    """Picks the best seed of a configuration by its validation metrics.

    Each seed that ran every fold is averaged over its folds, and the seeds
    are ranked like runs in `select_best_run`: AUC-ROC, then F1-score, then
    lowest log loss, then the smallest seed. A seed is one training recipe
    over every fold, so its fold models can be reported together as an
    ensemble on test (`statistics.seed_ensemble`).

    Args:
        payload: Validation results of one configuration.

    Returns:
        The selected seed.

    Raises:
        ValueError: If the payload is not from the validation cohort, no seed
            ran every fold, or a run lacks a ranking metric.
    """
    if payload.get("cohort") != VALIDATION_COHORT:
        raise ValueError(
            f"Seeds are selected on validation metrics only, not on cohort "
            f"{payload.get('cohort')!r}."
        )
    for run in payload["individual_runs"]:
        missing = [name for name in RANKING_METRICS if name not in run]
        if missing:
            raise ValueError(
                f"Run {run.get('run_id')!r} lacks validation metrics: {missing}"
            )
    seeds = seed_means(payload, RANKING_METRICS)
    if not seeds:
        raise ValueError("No seed ran every fold.")
    return min(
        seeds,
        key=lambda seed: (
            -seeds[seed]["auc"],
            -seeds[seed]["f1_score"],
            seeds[seed]["log_loss"],
            seed,
        ),
    )


def select_best_validation_run(val_results_path: str, fold: int | None = None) -> str:
    """Selects the best run from a validation results JSON.

    Args:
        val_results_path: Path to the results file written by the evaluation
            script for the validation cohort of one configuration.
        fold: Select among the runs of this fold only. Defaults to every run.

    Returns:
        The run ID of the best run on validation.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the file was not computed on the validation cohort, has
            no runs (of the fold), or a run lacks a ranking metric.
    """
    if not os.path.exists(val_results_path):
        raise FileNotFoundError(f"Validation results not found at: {val_results_path}")

    with open(val_results_path) as file:
        payload = json.load(file)

    if payload.get("cohort") != VALIDATION_COHORT:
        raise ValueError(
            f"{val_results_path} holds metrics for cohort {payload.get('cohort')!r}; "
            "selection reads validation metrics only."
        )
    runs = payload.get("individual_runs", [])
    if fold is not None:
        runs = [run for run in runs if run.get("fold") == fold]
        if not runs:
            raise ValueError(f"{val_results_path} has no runs of fold {fold}.")
    return select_best_run(runs)


def select_backbone(
    layout: ResultsLayout, fold: int, configuration: str | None = None
) -> RunSpec:
    """Selects the baseline run of a fold to build transfer learning heads on.

    Reads the validation results of one baseline configuration, picks the best
    run of the fold with `select_best_run` (each fold's baseline is validated on
    that fold's validation cohort), and returns that run's spec (found through
    its history). The spec gives the checkpoint path and the heads'
    `backbone_id` and fold.

    Args:
        layout: The results layout to read from.
        fold: The cross-validation fold.
        configuration: The `config_id` of the baseline configuration to select
            within. Optional when exactly one baseline configuration has
            validation results.

    Returns:
        The spec of the selected baseline run of the fold.

    Raises:
        FileNotFoundError: If no baseline has validation results yet.
        ValueError: If several baseline configurations have validation results
            and none was named, if the results are not from the validation
            cohort, the fold has no evaluated run, or the selected run has no
            history.
    """
    if configuration is None:
        configurations = layout.configs_with_metrics(
            Paradigm.BASELINE, VALIDATION_COHORT
        )
        if not configurations:
            raise FileNotFoundError(
                f"No validation results for the baseline under {layout.root}. "
                "Run scripts/metrics/evaluate_baseline.py first."
            )
        if len(configurations) > 1:
            raise ValueError(
                "Several baseline configurations have validation results "
                f"({configurations}); name the configuration to select from."
            )
        configuration = configurations[0]

    selected = select_best_validation_run(
        layout.metrics_path(Paradigm.BASELINE, configuration, VALIDATION_COHORT),
        fold,
    )
    for history in load_runs(layout, Paradigm.BASELINE, configuration):
        if history.run_id == selected:
            return history.spec
    raise ValueError(
        f"The run {selected!r} selected on validation has no history under "
        f"baseline configuration {configuration!r}."
    )
