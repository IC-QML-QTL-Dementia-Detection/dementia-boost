"""Multiseed training script for the classical baseline CNN on every fold.

This script trains the baseline LeNet-based Convolutional Neural Network on
every cross-validation fold of the split on disk, with 100 random seeds (0 to
99) per fold, using raw logits output and BCEWithLogitsLoss on preprocessed
NIfTI axial slices. Each run trains on its fold's training cohort and is
monitored on its fold's validation cohort; the test cohort is never loaded
here. Each run is described by a `RunSpec` (which records the split and the
fold it trained on); its checkpoint, per-epoch history, and configuration are
written where `ResultsLayout` puts them, and a run whose checkpoint exists is
skipped. Loss plots are rendered from the histories by
`scripts/viz/visualize_loss.py`.

`--shard i/k` trains every k-th run of the (fold, seed) list starting at run
i, so k processes started with `0/k` to `k-1/k` split the sweep; a killed
shard is restarted with the same command and skips the finished runs. Every
shard running at the same time must use the same k. `--threads N` sets the
PyTorch threads per process.
"""

import argparse

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from dementia_boost.core.identity import Paradigm, RunSpec, label
from dementia_boost.core.layout import ResultsLayout
from dementia_boost.core.reproducibility import set_seed
from dementia_boost.data import OasisDataLoader
from dementia_boost.data.split_manifest import read_n_folds, read_split_id
from dementia_boost.models.classical_cnn import (
    ClassicalClassifierHead,
    DementiaClassifier,
    LeNetFeatureExtractor,
)
from dementia_boost.telemetry.logger import setup_logger
from dementia_boost.training.grid import run_pending, shard, shard_argument
from dementia_boost.training.optimization import build_optimizer, build_scheduler
from dementia_boost.training.trainer import BaselineTrainer

DEFAULT_EXPERIMENT_SEEDS: range = range(0, 100)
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


def parse_arguments() -> argparse.Namespace:
    """Parses the command-line options.

    Returns:
        The namespace with `shard` (the pair `(index, count)`) and `threads`
        (None to keep PyTorch's default).
    """
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--shard",
        type=shard_argument,
        default=(0, 1),
        metavar="I/K",
        help="Train only shard I of K (round-robin over the fold and seed "
        "list); default 0/1, every run.",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=None,
        metavar="N",
        help="PyTorch threads per process (default: PyTorch's own).",
    )
    return parser.parse_args()


def build_spec(seed: int, split_id: str, fold: int) -> RunSpec:
    """Builds the specification of one baseline run.

    Args:
        seed: Random seed of the run.
        split_id: ID of the cross-validation scheme the run trains on.
        fold: The fold the run trains and validates on.

    Returns:
        The baseline spec.
    """
    return RunSpec(
        paradigm=Paradigm.BASELINE,
        lr=DEFAULT_LEARNING_RATE,
        lr_step_size=DEFAULT_LR_STEP_SIZE,
        lr_gamma=DEFAULT_LR_GAMMA,
        epochs=DEFAULT_EPOCHS_PER_RUN,
        batch_size=DEFAULT_BATCH_SIZE,
        split_id=split_id,
        seed=seed,
        fold=fold,
    )


def main() -> None:
    """Trains the baseline runs of this shard, fold by fold."""
    arguments = parse_arguments()
    index, count = arguments.shard
    if arguments.threads is not None:
        torch.set_num_threads(arguments.threads)
    logger = setup_logger(f"baseline_train_shard_{index}of{count}")
    device = get_device()
    logger.info(f"Target Device: {device}")

    layout = ResultsLayout()
    split_id = read_split_id(OasisDataLoader.RESULTS_PATH)
    n_folds = read_n_folds(OasisDataLoader.RESULTS_PATH)
    specs = [
        build_spec(seed, split_id, fold)
        for fold in range(n_folds)
        for seed in DEFAULT_EXPERIMENT_SEEDS
    ]
    own = shard(specs, index, count)
    logger.info(
        f"Split {split_id}, {n_folds} folds: shard {index}/{count} holds "
        f"{len(own)} of {len(specs)} runs."
    )

    loader_manager = OasisDataLoader(batch_size=DEFAULT_BATCH_SIZE)
    loaders: dict[int, tuple[DataLoader, DataLoader]] = {}

    def train(spec: RunSpec) -> None:
        """Trains one baseline run on its fold's cohorts."""
        fold = spec.fold
        if fold is None:
            raise ValueError(f"{label(spec)} has no fold.")
        if fold not in loaders:
            loaders[fold] = (
                loader_manager.get_data_loader("train", fold),
                loader_manager.get_data_loader("val", fold),
            )
        train_loader, val_loader = loaders[fold]

        logger.info(f"=== Starting Experiment: {label(spec)} ===")
        set_seed(spec.seed)

        model = DementiaClassifier(
            feature_extractor=LeNetFeatureExtractor(),
            classifier_head=ClassicalClassifierHead(use_sigmoid=False),
        ).to(device)
        optimizer = build_optimizer(model, spec)

        trainer = BaselineTrainer(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            criterion=nn.BCEWithLogitsLoss(),
            optimizer=optimizer,
            scheduler=build_scheduler(optimizer, spec),
            device=device,
            logger=logger,
            spec=spec,
            layout=layout,
            eval_every=DEFAULT_EVAL_EVERY,
            extras={"torch_device": str(device)},
        )
        trainer.train()
        logger.info(f"=== Completed Experiment: {label(spec)} ===\n")

    trained = run_pending(own, layout, train, logger)
    logger.info(
        f"Shard {index}/{count} complete: trained {len(trained)}, skipped "
        f"{len(own) - len(trained)}."
    )


if __name__ == "__main__":
    main()
