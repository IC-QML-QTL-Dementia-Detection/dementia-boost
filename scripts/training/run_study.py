"""Runs a parameter study of the Qiskit QTL head, or one shard of it.

A study file (TOML, under `configs/studies/`) lists the cells of one stage of
the parameter search, the seeds each cell runs, and optionally the folds;
`dementia_boost.training.grid` describes the format. This script selects the
backbone of each of the study's folds on that fold's validation cohort, checks
that it was trained on the split on disk, expands the study into its runs,
writes the study manifest, extracts each fold's features once (only for the
folds its shard needs), and trains the runs of its shard that have no
checkpoint yet, each through `train_qiskit_qtl_run`, the same code as the
Qiskit training script.

Sharding: `--shard i/k` trains every k-th run starting at run i, so k
processes started with `0/k` to `k-1/k` split the study without overlap. A
killed shard is restarted with the same command and skips the finished runs.
Every shard running at the same time must use the same k. Each process uses
one thread for PyTorch and for Aer by default (`--threads`), so k processes
fit on k cores:

    for i in $(seq 0 7); do
        uv run scripts/training/run_study.py configs/studies/lr_search.toml \\
            --shard $i/8 &
    done

`--dry-run` trains nothing and writes nothing: it prints the cells, how many
runs are done, the runs of each shard still to train with a time estimate from
the finished runs' histories, and the configurations the study shares with
other recorded studies (their shards should not run at the same time).
"""

import argparse
import statistics
import sys
from collections.abc import Sequence

import torch

from dementia_boost.core.identity import RunSpec, config_id, label
from dementia_boost.core.layout import ResultsLayout
from dementia_boost.data.data_loader import OasisDataLoader
from dementia_boost.data.split_manifest import read_n_folds
from dementia_boost.models.quantum_cnn import resolve_qiskit_estimator
from dementia_boost.telemetry.logger import setup_logger
from dementia_boost.training.fold_features import FoldFeatureCache
from dementia_boost.training.grid import (
    Study,
    StudyCollisionError,
    StudyError,
    expand,
    finished_run_seconds,
    load_study,
    overlapping_studies,
    run_pending,
    shard,
    shard_argument,
    study_folds,
    write_study_manifest,
)
from dementia_boost.training.qiskit_run import train_qiskit_qtl_run

DEFAULT_THREADS: int = 1
FEATURE_BATCH_SIZE: int = 64
SECONDS_PER_HOUR: float = 3600.0


def parse_arguments() -> argparse.Namespace:
    """Parses the command-line options.

    Returns:
        The namespace with `study` (the study file), `shard` (the pair
        `(index, count)`), `threads`, and `dry_run`.
    """
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("study", help="Path of the TOML study file.")
    parser.add_argument(
        "--shard",
        type=shard_argument,
        default=(0, 1),
        metavar="I/K",
        help="Train only shard I of K (round-robin over the run list); "
        "default 0/1, the whole study.",
    )
    parser.add_argument(
        "--threads",
        type=_positive_int,
        default=DEFAULT_THREADS,
        metavar="N",
        help=f"Threads for PyTorch and for Aer (default {DEFAULT_THREADS}, for "
        "one process per core).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the cells, progress, and time estimate per shard; train "
        "and write nothing.",
    )
    return parser.parse_args()


def _positive_int(text: str) -> int:
    """Parses a strictly positive integer for the command line.

    Args:
        text: The argument as typed.

    Returns:
        The integer.

    Raises:
        argparse.ArgumentTypeError: If the value is not a positive integer.
    """
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"expected a positive integer, got {text}")
    return value


def print_dry_run(
    study: Study,
    specs: Sequence[RunSpec],
    count: int,
    layout: ResultsLayout,
) -> None:
    """Prints the cells, progress, per-shard work, and shared configurations.

    The time of a pending run is the median finished run of its cell, or of
    the whole study when its cell has none; with no finished run at all, no
    estimate is printed.

    Args:
        study: The study.
        specs: Its runs, as `expand` returns them.
        count: The number of shards to report.
        layout: Where checkpoints, histories, and other manifests are.
    """
    per_cell = len(specs) // len(study.cells())
    done = [layout.is_done(spec) for spec in specs]
    n_folds = per_cell // len(study.seeds)
    print(
        f"Study {study.name}: {len(study.cells())} cells x {n_folds} folds x "
        f"{len(study.seeds)} seeds"
    )
    print(f"Runs: {len(specs)}, done: {sum(done)}\n")
    for position, varied in enumerate(study.cells()):
        cell = slice(position * per_cell, (position + 1) * per_cell)
        print(
            f"  {config_id(specs[cell.start])}  {sum(done[cell])}/{per_cell} done  "
            f"{varied or 'fixed fields only'}"
        )

    seconds = finished_run_seconds(specs, layout)
    fallback = statistics.median(seconds.values()) if seconds else None
    print()
    for index in range(count):
        pending = [s for s in shard(specs, index, count) if not layout.is_done(s)]
        estimates = [seconds.get(config_id(spec), fallback) for spec in pending]
        if pending and None not in estimates:
            hours = sum(e for e in estimates if e is not None) / SECONDS_PER_HOUR
            estimate = f"about {hours:.1f} h"
        else:
            estimate = "no finished run to estimate from" if pending else "done"
        print(f"  shard {index}/{count}: {len(pending)} runs to train, {estimate}")

    shared = overlapping_studies(study.name, specs, layout)
    for other, configurations in shared.items():
        print(
            f"\nShares {len(configurations)} configurations with study {other} "
            f"({', '.join(configurations)}); do not run both at the same time."
        )


def main() -> None:
    """Runs one shard of a study, or prints its dry run."""
    arguments = parse_arguments()
    index, count = arguments.shard

    try:
        study = load_study(arguments.study)
    except StudyError as error:
        sys.exit(f"Invalid study file: {error}")

    torch.set_num_threads(arguments.threads)
    logger = setup_logger(f"study_{study.name}_shard_{index}of{count}")
    layout = ResultsLayout()
    device = torch.device("cpu")
    folds = FoldFeatureCache(
        layout, OasisDataLoader(batch_size=FEATURE_BATCH_SIZE), device, logger
    )

    try:
        split_folds = range(read_n_folds(OasisDataLoader.RESULTS_PATH))
        backbones = {
            fold: folds.backbone(fold) for fold in study_folds(study, split_folds)
        }
        specs = expand(study, backbones)
    except StudyError as error:
        logger.error(f"Invalid study {study.name}: {error}")
        sys.exit(1)
    except (FileNotFoundError, ValueError) as error:
        logger.error(f"Failed to select the baseline backbones: {error}")
        sys.exit(1)

    if arguments.dry_run:
        print_dry_run(study, specs, count, layout)
        return

    try:
        write_study_manifest(study, backbones, specs, layout)
    except StudyCollisionError as error:
        logger.error(str(error))
        sys.exit(1)

    own = shard(specs, index, count)
    logger.info(
        f"Study {study.name}, shard {index}/{count}: {len(own)} of {len(specs)} "
        f"runs on folds {sorted(backbones)}, {arguments.threads} thread(s)."
    )

    def train(spec: RunSpec) -> None:
        """Trains one run on its fold's cached features at its batch size."""
        if spec.fold is None:
            raise ValueError(f"{label(spec)} has no fold.")
        fold = folds.get(spec.fold)
        train_loader, val_loader = fold.loaders(spec.batch_size)
        train_qiskit_qtl_run(
            spec,
            feature_extractor=fold.feature_extractor,
            train_loader=train_loader,
            val_loader=val_loader,
            layout=layout,
            logger=logger,
            device=device,
            estimator=resolve_qiskit_estimator(max_threads=arguments.threads),
        )

    trained = run_pending(own, layout, train, logger)
    logger.info(
        f"Shard {index}/{count} of study {study.name} complete: trained "
        f"{len(trained)}, skipped {len(own) - len(trained)}."
    )


if __name__ == "__main__":
    main()
