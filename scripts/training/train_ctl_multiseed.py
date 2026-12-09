"""Multiseed Classical Transfer Learning (CTL) training on every fold.

For every cross-validation fold of the split on disk, this script selects the
fold's backbone (the baseline run with the best metrics on the fold's
validation cohort), extracts the fold's training and validation features once,
and trains newly initialized classical dense heads with 20 random seeds (0 to
19) per fold using BCEWithLogitsLoss. The test cohort is never loaded here.
Each run is described by a `RunSpec` that records its fold and the fold's
baseline as its `backbone_id`; checkpoints, per-epoch histories, and
configuration are written where `ResultsLayout` puts them, and a run whose
checkpoint exists is skipped. Loss plots are rendered from the histories by
`scripts/viz/visualize_loss.py`.

`--head` picks the classical head from the registry (the base paper's head by
default, or `tanh_bottleneck`, the quantum head's classical layers without the
circuit), `--hidden_features` sets its hidden width, `--seeds N` runs only the
first N seeds of each fold, and `--shard I/K` trains every K-th run of the
(fold, seed) list, as in the baseline script.
"""

import argparse
import sys

import torch
import torch.nn as nn

from dementia_boost.core.identity import (
    DEFAULT_CLASSICAL_HEAD,
    Paradigm,
    RunSpec,
    label,
    run_id,
)
from dementia_boost.core.layout import ResultsLayout
from dementia_boost.core.reproducibility import set_seed
from dementia_boost.data.data_loader import OasisDataLoader
from dementia_boost.data.split_manifest import read_n_folds
from dementia_boost.models.builder import assemble_dementia_classifier
from dementia_boost.models.classical_cnn import (
    CLASSICAL_HEADS,
    ClassicalClassifierHead,
    classical_head_for,
    stored_hidden_features,
)
from dementia_boost.telemetry.logger import setup_logger
from dementia_boost.training.fold_features import FoldFeatureCache
from dementia_boost.training.grid import run_pending, shard, shard_argument
from dementia_boost.training.optimization import build_optimizer, build_scheduler
from dementia_boost.training.trainer import BaselineTrainer

DEFAULT_EXPERIMENT_SEEDS: range = range(0, 20)
DEFAULT_EPOCHS_PER_RUN: int = 100
DEFAULT_BATCH_SIZE: int = 64
DEFAULT_LEARNING_RATE: float = 1e-4
DEFAULT_LR_STEP_SIZE: int = 10
DEFAULT_LR_GAMMA: float = 0.75
DEFAULT_EVAL_EVERY: int = 1


def get_device() -> torch.device:
    """Selects the best available hardware accelerator device.

    Returns:
        A torch.device corresponding to CUDA, MPS, or CPU.
    """
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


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


def parse_arguments() -> argparse.Namespace:
    """Parses the command-line options of the sweep.

    Returns:
        The namespace with `head` (the classical head name), `hidden_features`
        (its width, or None for the head's default), `seeds` (how many of the
        default seeds to run per fold, or None for all), and `shard`.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--head",
        choices=sorted(CLASSICAL_HEADS),
        default=DEFAULT_CLASSICAL_HEAD,
        help="Classical head on the frozen backbone; part of the configuration.",
    )
    parser.add_argument(
        "--hidden_features",
        type=_positive_int,
        default=None,
        metavar="N",
        help="Hidden width of the head (default: the head's own, 5 for paper and "
        "6 for tanh_bottleneck); part of the configuration.",
    )
    parser.add_argument(
        "--seeds",
        type=_positive_int,
        default=None,
        metavar="N",
        help="Run only the first N seeds of each fold. Extending later reuses "
        "the same configuration.",
    )
    parser.add_argument(
        "--shard",
        type=shard_argument,
        default=(0, 1),
        metavar="I/K",
        help="Train only shard I of K (round-robin over the fold and seed "
        "list); default 0/1, every run.",
    )
    return parser.parse_args()


def build_spec(
    seed: int,
    backbone: RunSpec,
    head: str = DEFAULT_CLASSICAL_HEAD,
    hidden_features: int | None = None,
) -> RunSpec:
    """Builds the specification of one CTL run on a selected baseline.

    Args:
        seed: Random seed of the run.
        backbone: Spec of the fold's baseline run the head is built on.
        head: Registry name of the classical head.
        hidden_features: Hidden width of the head, or None for its default.

    Returns:
        The CTL spec, trained on the same split and fold as its backbone.
    """
    return RunSpec(
        paradigm=Paradigm.CTL,
        lr=DEFAULT_LEARNING_RATE,
        lr_step_size=DEFAULT_LR_STEP_SIZE,
        lr_gamma=DEFAULT_LR_GAMMA,
        epochs=DEFAULT_EPOCHS_PER_RUN,
        batch_size=DEFAULT_BATCH_SIZE,
        split_id=backbone.split_id,
        seed=seed,
        fold=backbone.fold,
        backbone_id=run_id(backbone),
        head=head,
        hidden_features=stored_hidden_features(head, hidden_features),
    )


def main() -> None:
    """Executes Classical Transfer Learning on every fold's cached embeddings."""
    arguments = parse_arguments()
    index, count = arguments.shard
    seeds = DEFAULT_EXPERIMENT_SEEDS[: arguments.seeds]
    logger = setup_logger(f"classical_ctl_shard_{index}of{count}")
    device = get_device()
    logger.info(f"Target Device: {device}")
    layout = ResultsLayout()
    folds = FoldFeatureCache(
        layout, OasisDataLoader(batch_size=DEFAULT_BATCH_SIZE), device, logger
    )

    try:
        specs = [
            build_spec(
                seed, folds.backbone(fold), arguments.head, arguments.hidden_features
            )
            for fold in range(read_n_folds(OasisDataLoader.RESULTS_PATH))
            for seed in seeds
        ]
    except (FileNotFoundError, ValueError) as error:
        logger.error(f"Failed to select the baseline backbones: {error}")
        sys.exit(1)
    own = shard(specs, index, count)
    logger.info(f"Shard {index}/{count} holds {len(own)} of {len(specs)} CTL runs.")

    def train(spec: RunSpec) -> None:
        """Trains one CTL head on its fold's cached features."""
        if spec.fold is None:
            raise ValueError(f"{label(spec)} has no fold.")
        fold = folds.get(spec.fold)
        train_loader, val_loader = fold.loaders(spec.batch_size)

        logger.info(f"=== Starting CTL Experiment: {label(spec)} ===")
        set_seed(spec.seed)

        head = classical_head_for(spec).to(device)
        head.apply(ClassicalClassifierHead.apply_glorot_init)
        full_model = assemble_dementia_classifier(
            feature_extractor=fold.feature_extractor,
            classifier_head=head,
        )
        optimizer = build_optimizer(head, spec)

        trainer = BaselineTrainer(
            model=head,
            train_loader=train_loader,
            val_loader=val_loader,
            criterion=nn.BCEWithLogitsLoss(),
            optimizer=optimizer,
            scheduler=build_scheduler(optimizer, spec),
            device=device,
            logger=logger,
            spec=spec,
            layout=layout,
            save_model=full_model,
            eval_every=DEFAULT_EVAL_EVERY,
            extras={"torch_device": str(device)},
        )
        trainer.train()
        logger.info(f"=== Completed CTL Experiment: {label(spec)} ===\n")

    trained = run_pending(own, layout, train, logger)
    logger.info(
        f"Shard {index}/{count} complete: trained {len(trained)}, skipped "
        f"{len(own) - len(trained)}."
    )


if __name__ == "__main__":
    main()
