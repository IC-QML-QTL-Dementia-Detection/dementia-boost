"""Multiseed Qiskit Quantum Transfer Learning (QTL) training on every fold.

For every cross-validation fold of the split on disk, this script selects the
fold's backbone (the baseline run with the best metrics on the fold's
validation cohort), extracts the fold's training and validation features once,
and trains a hybrid Qiskit v2.x Dressed Quantum Network (DQN) classification
head with 20 random seeds (0 to 19) per fold using BCEWithLogitsLoss on NIfTI
axial slices. The test cohort is never loaded here.

Gradient strategy: exact parameter-shift scales linearly with the number of
differentiable parameters (72 circuit weights + 6 angle-embedded inputs at the
default 6-qubit, 4-layer depth), which makes a single training batch take on
the order of tens of minutes. The quantum layer instead takes a loss-level SPSA
gradient, which evaluates only 2 perturbed states per sample regardless of
parameter count, at the cost of exact gradient fidelity (stochastic
approximation instead of analytic parameter-shift). The perturbation signs are
drawn from a generator seeded with the run seed. This trade-off is necessary
to keep the 100-run (5 folds of 20 seeds), 100-epoch sweep computationally
tractable.

`--embedding` picks the embedding in front of the Ansatz (`angle`, the
default, `rx`, `zz_feature_map`, or `zz_feature_map_linear`), `--ansatz` picks
the Ansatz, the variational block (`paper`, the base paper's block, by
default), `--reupload` repeats the embedding before every layer,
`--quantum_lr X` trains the circuit weights at their own learning rate (the
classical layers keep the default rate), `--seeds N` runs only the first N
seeds of each fold for a quick check, and `--shard I/K` trains every K-th run
of the (fold, seed) list, as in the baseline script.

Each run is described by a `RunSpec` (qubits, layers, embedding, Ansatz,
re-uploading, circuit learning rate, gradient method, SPSA step, the fold, and
the fold's baseline as `backbone_id`), built by `build_qiskit_qtl_spec` from the
reference configuration (6 qubits, 4 layers), and trained by
`train_qiskit_qtl_run`, the same code the study runner uses. Checkpoints,
per-epoch histories, and configuration are written where `ResultsLayout` puts
them, and a run whose checkpoint exists is skipped. Loss plots are rendered
from the histories by `scripts/viz/visualize_loss.py`. Circuits run on Aer's
noiseless state-vector estimator, so a forward pass over the validation set is
cheap and validation is evaluated every epoch.
"""

import argparse
import sys

import torch

from dementia_boost.core.identity import RunSpec, label
from dementia_boost.core.layout import ResultsLayout
from dementia_boost.data.data_loader import OasisDataLoader
from dementia_boost.data.split_manifest import read_n_folds
from dementia_boost.models.quantum_cnn import (
    BLOCKS,
    DEFAULT_BLOCK,
    DEFAULT_EMBEDDING,
    EMBEDDINGS,
)
from dementia_boost.telemetry.logger import setup_logger
from dementia_boost.training.fold_features import FoldFeatureCache
from dementia_boost.training.grid import run_pending, shard, shard_argument
from dementia_boost.training.qiskit_run import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_LEARNING_RATE,
    DEFAULT_N_LAYERS,
    DEFAULT_N_QUBITS,
    build_qiskit_qtl_spec,
    train_qiskit_qtl_run,
)

DEFAULT_EXPERIMENT_SEEDS: range = range(0, 20)
DEFAULT_TORCH_DEVICE: str = "cpu"


def get_device(device_name: str | None = None) -> torch.device:
    """Resolves the target PyTorch execution device with optional manual override.

    When an explicit device string is provided, returns that device. If no
    override is given, defaults to `DEFAULT_TORCH_DEVICE` to avoid unnecessary GPU
    transfer latency for low-qubit quantum transfer learning workflows, while
    supporting 'auto' for automatic accelerator detection.

    Args:
        device_name: Optional device string ('cpu', 'cuda', 'mps', 'auto').
            If None, uses `DEFAULT_TORCH_DEVICE`. If 'auto', detects available
            hardware accelerators (CUDA, MPS) with fallback to CPU.

    Returns:
        A torch.device instance.
    """
    target = device_name if device_name is not None else DEFAULT_TORCH_DEVICE

    if target == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")

    return torch.device(target)


def parse_arguments() -> argparse.Namespace:
    """Parses the command-line options of the sweep.

    Returns:
        The namespace with `embedding` (the embedding name), `ansatz` (the
        Ansatz name), `reupload`, `quantum_lr` (the circuit learning rate, or
        None to share the classical rate), and `seeds` (how many of the
        default seeds to run, or None for all).
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--embedding",
        choices=sorted(EMBEDDINGS),
        default=DEFAULT_EMBEDDING,
        help="Embedding in front of the Ansatz; part of the configuration, so "
        "each embedding is its own set of runs.",
    )
    parser.add_argument(
        "--ansatz",
        choices=sorted(BLOCKS),
        default=DEFAULT_BLOCK,
        help="Ansatz (variational block) after the embedding; part of the "
        "configuration.",
    )
    parser.add_argument(
        "--reupload",
        action="store_true",
        help="Repeat the embedding before every layer (data re-uploading); part "
        "of the configuration.",
    )
    parser.add_argument(
        "--quantum_lr",
        type=_positive_float,
        default=None,
        metavar="X",
        help="Learning rate of the circuit weights (default: the classical "
        f"rate, {DEFAULT_LEARNING_RATE:g}); part of the configuration, and an "
        "explicit value is a different configuration from the default even "
        "when equal to it.",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        default=None,
        metavar="N",
        help="Run only the first N seeds of each fold (for a quick check). "
        "Extending later reuses the same configuration.",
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


def _positive_float(text: str) -> float:
    """Parses a strictly positive float for the command line.

    Args:
        text: The argument as typed.

    Returns:
        The float.

    Raises:
        argparse.ArgumentTypeError: If the value is not a positive number.
    """
    value = float(text)
    if not value > 0:
        raise argparse.ArgumentTypeError(f"expected a positive number, got {text}")
    return value


def main() -> None:
    """Executes the Qiskit QTL sweep over every fold's cached embeddings."""
    arguments = parse_arguments()
    index, count = arguments.shard
    seeds = DEFAULT_EXPERIMENT_SEEDS[: arguments.seeds]
    logger = setup_logger(f"qiskit_qtl_shard_{index}of{count}")
    device = get_device()
    logger.info(f"Target PyTorch Device: {device}")
    layout = ResultsLayout()
    folds = FoldFeatureCache(
        layout, OasisDataLoader(batch_size=DEFAULT_BATCH_SIZE), device, logger
    )

    try:
        specs = [
            build_qiskit_qtl_spec(
                seed,
                folds.backbone(fold),
                embedding=arguments.embedding,
                ansatz=arguments.ansatz,
                reupload=arguments.reupload,
                quantum_lr=arguments.quantum_lr,
            )
            for fold in range(read_n_folds(OasisDataLoader.RESULTS_PATH))
            for seed in seeds
        ]
    except (FileNotFoundError, ValueError) as error:
        logger.error(f"Failed to select the baseline backbones: {error}")
        sys.exit(1)
    own = shard(specs, index, count)
    logger.info(
        f"Qiskit QTL sweep ({arguments.embedding} embedding, {arguments.ansatz} "
        f"Ansatz, re-uploading {arguments.reupload}, {DEFAULT_N_QUBITS} qubits, "
        f"{DEFAULT_N_LAYERS} layers, circuit learning rate "
        f"{arguments.quantum_lr or DEFAULT_LEARNING_RATE:g}): shard "
        f"{index}/{count} holds {len(own)} of {len(specs)} runs."
    )
    logger.warning(
        "SPSA gradients are a stochastic approximation, not the exact "
        "parameter-shift gradient used for correctness testing. This trades "
        "gradient fidelity for tractable runtime at this circuit depth."
    )

    def train(spec: RunSpec) -> None:
        """Trains one Qiskit QTL head on its fold's cached features."""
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
        )

    trained = run_pending(own, layout, train, logger)
    logger.info(
        f"Shard {index}/{count} complete: trained {len(trained)}, skipped "
        f"{len(own) - len(trained)}."
    )


if __name__ == "__main__":
    main()
