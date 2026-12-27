"""Evaluation of saved checkpoints on the validation and test cohorts.

Every checkpoint is evaluated once per cohort of its own fold: on the fold's
validation cohort and on the shared test cohort. Validation metrics feed model
selection; test metrics are only reported. The two are written to separate files
per configuration, each holding the runs of every fold (each run records its
fold and seed) and the configuration they were computed for, so a consumer can
never confuse cohorts or mix configurations, and, when given, the subject of
each slice per fold, so metrics can also be computed per patient.
"""

import os
from collections.abc import Callable, Mapping, Sequence
from logging import Logger

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from dementia_boost.core.identity import Paradigm, RunSpec, run_id
from dementia_boost.core.layout import ResultsLayout, config_payload
from dementia_boost.telemetry.metrics import EvaluationResult, MetricsAnalyzer
from dementia_boost.telemetry.run_listing import group_by_config, load_runs
from dementia_boost.training.evaluator import ModelEvaluator


def evaluate_checkpoints(
    evaluator: ModelEvaluator,
    checkpoints: Sequence[tuple[str, str]],
    loaders: Mapping[str, DataLoader],
) -> dict[str, list[EvaluationResult]]:
    """Evaluates each checkpoint on every cohort loader.

    The weights of a checkpoint are loaded once and used for all cohorts.

    Args:
        evaluator: Evaluator holding the architecture the checkpoints fit.
        checkpoints: `(run_id, checkpoint path)` pairs, evaluated in order.
        loaders: Mapping of cohort name to its DataLoader.

    Returns:
        Mapping of cohort name to one `EvaluationResult` per checkpoint, in
        checkpoint order.
    """
    results: dict[str, list[EvaluationResult]] = {cohort: [] for cohort in loaders}
    for checkpoint_run_id, path in checkpoints:
        evaluator.load_weights(path)
        for cohort, loader in loaders.items():
            y_true, y_prob = evaluator.predict(loader)
            results[cohort].append(
                MetricsAnalyzer.calculate_metrics(checkpoint_run_id, y_true, y_prob)
            )
    return results


def log_cohort_summaries(
    logger: Logger, results_by_cohort: Mapping[str, list[EvaluationResult]]
) -> None:
    """Logs the mean and standard deviation of each metric, per cohort.

    Args:
        logger: Logger that receives one line per cohort and metric.
        results_by_cohort: Output of `evaluate_checkpoints`.
    """
    labels = (
        ("Acc", "accuracy"),
        ("Precision", "precision"),
        ("Recall", "recall"),
        ("F1", "f1_score"),
        ("AUC", "auc"),
    )
    for cohort, results in results_by_cohort.items():
        stats = MetricsAnalyzer.aggregate_results(results)
        for label, key in labels:
            logger.info(
                f"[{cohort}] Mean {label}: {stats[key].mean:.4f} "
                f"\\pm {stats[key].std:.4f}"
            )


def save_configuration_results(
    layout: ResultsLayout,
    spec: RunSpec,
    results_by_cohort: Mapping[str, list[EvaluationResult]],
    subjects_by_fold: Mapping[int, Mapping[str, Sequence[str]]] | None = None,
) -> dict[str, str]:
    """Aggregates and saves one configuration's results, a file per cohort.

    The statistics of a file are over every run it holds, so over every fold
    and seed of the configuration.

    Args:
        layout: The results layout that decides the file paths.
        spec: The spec of any run of the configuration.
        results_by_cohort: The configuration's results per cohort, each result
            recording its fold.
        subjects_by_fold: Optional mapping of fold to, per cohort, the subject
            of each slice in the order of the labels. Stored per fold, and as a
            single list when every fold shares it (the test cohort).

    Returns:
        Mapping of cohort name to the path written.

    Raises:
        ValueError: If a run's labels do not have one subject each in its
            fold's list for the cohort.
    """
    configuration = config_payload(spec)
    paths: dict[str, str] = {}
    for cohort, results in results_by_cohort.items():
        fold_subjects = (
            {fold: list(cohorts[cohort]) for fold, cohorts in subjects_by_fold.items()}
            if subjects_by_fold is not None
            else None
        )
        if fold_subjects is not None:
            for result in results:
                expected = (
                    fold_subjects.get(result.fold) if result.fold is not None else None
                )
                if expected is None or len(result.y_true) != len(expected):
                    raise ValueError(
                        f"The {cohort} subjects of fold {result.fold} do not match "
                        f"the {len(result.y_true)} evaluated slices of run "
                        f"{result.run_id}."
                    )
        shared = _shared_subjects(fold_subjects)
        path = layout.metrics_path(spec.paradigm, configuration["config_id"], cohort)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        MetricsAnalyzer.save_to_json(
            results,
            MetricsAnalyzer.aggregate_results(results),
            path,
            cohort=cohort,
            configuration=configuration,
            subject_ids=shared,
            fold_subject_ids=fold_subjects,
        )
        paths[cohort] = path
    return paths


def _shared_subjects(
    fold_subjects: Mapping[int, Sequence[str]] | None,
) -> list[str] | None:
    """Returns the subject list every fold shares, or None if they differ.

    Args:
        fold_subjects: Subjects per fold for one cohort, or None.

    Returns:
        The common list (the test cohort), or None for a cohort whose subjects
        differ per fold (validation) or when no subjects were given.
    """
    if not fold_subjects:
        return None
    lists = [list(subjects) for subjects in fold_subjects.values()]
    return lists[0] if all(subjects == lists[0] for subjects in lists) else None


def evaluate_paradigm(
    layout: ResultsLayout,
    paradigm: Paradigm | str,
    build_model: Callable[[RunSpec], nn.Module],
    fold_loaders: Callable[[int], Mapping[str, DataLoader]],
    device: torch.device,
    logger: Logger,
    configuration: str | None = None,
    fold_subjects: Callable[[int], Mapping[str, Sequence[str]]] | None = None,
) -> dict[str, dict[str, list[EvaluationResult]]]:
    """Evaluates every finished run of a paradigm, configuration by configuration.

    Runs are found through their histories. A run whose checkpoint is missing
    (it did not finish) is left out. The model of each configuration is built
    from its own spec, so its architecture never comes from a constant. Each
    run is evaluated on the cohorts of its own fold, and every result records
    the run's seed and fold.

    Args:
        layout: The results layout to read runs from and write results to.
        paradigm: The paradigm to evaluate.
        build_model: Builds the model architecture a configuration's checkpoints
            fit, from the spec of one of its runs.
        fold_loaders: Gives, for a fold, the mapping of cohort name to its
            DataLoader (the fold's validation cohort and the test cohort).
        device: Device to run inference on.
        logger: Logger for progress and summaries.
        configuration: Restrict to one `config_id`. Defaults to all.
        fold_subjects: Optionally gives, for a fold, the mapping of cohort name
            to the subject of each slice its loader yields, stored in the
            results files.

    Returns:
        Mapping of `config_id` to the per-cohort results written for it, the
        runs ordered by fold, then as found. Empty if there is nothing to
        evaluate.
    """
    outcome: dict[str, dict[str, list[EvaluationResult]]] = {}
    groups = group_by_config(load_runs(layout, paradigm, configuration))
    loaders_of: dict[int, Mapping[str, DataLoader]] = {}

    for config, histories in groups.items():
        specs = [history.spec for history in histories]
        finished = [spec for spec in specs if layout.is_done(spec)]
        if len(finished) < len(specs):
            logger.warning(
                f"Configuration {config}: {len(specs) - len(finished)} run(s) "
                "without a checkpoint are left out."
            )
        if not finished:
            continue

        logger.info(f"Evaluating {len(finished)} run(s) of configuration {config}...")
        evaluator = ModelEvaluator(model=build_model(finished[0]), device=device)
        results: dict[str, list[EvaluationResult]] = {}
        subjects: dict[int, Mapping[str, Sequence[str]]] = {}
        for fold in sorted({_fold_of(spec) for spec in finished}):
            in_fold = [spec for spec in finished if spec.fold == fold]
            if fold not in loaders_of:
                loaders_of[fold] = fold_loaders(fold)
            checkpoints = [(run_id(s), layout.checkpoint_path(s)) for s in in_fold]
            fold_results = evaluate_checkpoints(
                evaluator, checkpoints, loaders_of[fold]
            )
            for cohort, cohort_results in fold_results.items():
                for result, spec in zip(cohort_results, in_fold, strict=True):
                    result.seed, result.fold = spec.seed, spec.fold
                results.setdefault(cohort, []).extend(cohort_results)
            if fold_subjects is not None:
                subjects[fold] = fold_subjects(fold)

        paths = save_configuration_results(
            layout, finished[0], results, subjects if fold_subjects else None
        )
        logger.info(f"Results saved to {paths}")
        log_cohort_summaries(logger, results)
        outcome[config] = results

    return outcome


def _fold_of(spec: RunSpec) -> int:
    """Returns the fold of a run, which every valid spec has.

    Args:
        spec: The run specification.

    Returns:
        The fold.

    Raises:
        ValueError: If the spec has no fold.
    """
    if spec.fold is None:
        raise ValueError(f"Run {run_id(spec)} has no fold.")
    return spec.fold
