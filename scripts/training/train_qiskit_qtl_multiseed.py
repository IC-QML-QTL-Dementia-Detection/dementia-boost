"""Multiseed Qiskit Quantum Transfer Learning (QTL) training with embedding caching.

This script selects the pre-trained classical CNN baseline with the best
validation metrics, extracts and caches the train and validation feature
representations once, and trains a hybrid Qiskit v2.x Dressed Quantum Network
(DQN) classification head across multiple random seeds (0 to 100) using
BCEWithLogitsLoss on NIfTI axial slices. The test cohort is never loaded here.

Gradient strategy: exact parameter-shift scales linearly with the number of
differentiable parameters (72 circuit weights + 6 angle-embedded inputs at the
default 6-qubit, 4-layer depth), which makes a single training batch take on
the order of tens of minutes. The quantum layer instead takes a loss-level SPSA
gradient, which evaluates only 2 perturbed states per sample regardless of
parameter count, at the cost of exact gradient fidelity (stochastic
approximation instead of analytic parameter-shift). The perturbation signs are
drawn from a generator seeded with the run seed. This trade-off is necessary
to keep the full 101-seed, 100-epoch sweep computationally tractable.

`--ansatz` picks the embedding in front of the variational block (`paper`, the
default, `zz_feature_map`, `rx`, or `zz_feature_map_linear`), `--block` picks
the variational block (`paper`, the base paper's block, by default),
`--reupload` repeats the embedding before every layer, `--quantum_lr X` trains
the circuit weights at their own learning rate (the classical layers keep the
default rate), and `--seeds N` runs only the first N seeds for a quick check.

Each run is described by a `RunSpec` (qubits, layers, embedding, block,
re-uploading, circuit learning rate, gradient method, SPSA step, and the
selected baseline as `backbone_id`), built by `build_qiskit_qtl_spec` from the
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

from dementia_boost.core.identity import label
from dementia_boost.core.layout import ResultsLayout
from dementia_boost.data.data_loader import OasisDataLoader
from dementia_boost.data.embedding_cache import FeatureCacheManager
from dementia_boost.data.split_manifest import read_split_id
from dementia_boost.models.builder import load_baseline_backbone
from dementia_boost.models.quantum_cnn import (
    BLOCKS,
    DEFAULT_BLOCK,
    DEFAULT_EMBEDDING,
    EMBEDDINGS,
)
from dementia_boost.telemetry.logger import setup_logger
from dementia_boost.telemetry.selection import select_backbone
from dementia_boost.training.qiskit_run import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_LEARNING_RATE,
    DEFAULT_N_LAYERS,
    DEFAULT_N_QUBITS,
    build_qiskit_qtl_spec,
    train_qiskit_qtl_run,
)

DEFAULT_EXPERIMENT_SEEDS: range = range(0, 101)
DEFAULT_ANSATZ: str = DEFAULT_EMBEDDING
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
        The namespace with `ansatz` (the embedding name), `block` (the
        variational block name), `reupload`, `quantum_lr` (the circuit
        learning rate, or None to share the classical rate), and `seeds` (how
        many of the default seeds to run, or None for all).
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--ansatz",
        choices=sorted(EMBEDDINGS),
        default=DEFAULT_ANSATZ,
        help="Embedding in front of the variational block; part of the "
        "configuration, so each embedding is its own set of runs.",
    )
    parser.add_argument(
        "--block",
        choices=sorted(BLOCKS),
        default=DEFAULT_BLOCK,
        help="Variational block after the embedding; part of the configuration.",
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
        help="Run only the first N seeds (for a quick check). Extending later "
        "reuses the same configuration.",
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
    """Executes Qiskit QTL sweep across seeds on cached embeddings."""
    arguments = parse_arguments()
    seeds = DEFAULT_EXPERIMENT_SEEDS[: arguments.seeds]
    logger = setup_logger("qiskit_qtl_multiseed_nifti")
    device = get_device()
    layout = ResultsLayout()

    try:
        backbone = select_backbone(layout)
    except (FileNotFoundError, ValueError) as error:
        logger.error(f"Failed to select the baseline backbone: {error}")
        sys.exit(1)

    split_id = read_split_id(OasisDataLoader.RESULTS_PATH)
    if backbone.split_id != split_id:
        logger.error(
            f"The selected baseline was trained on split {backbone.split_id}, but "
            f"the data on disk is split {split_id}. Retrain the baselines."
        )
        sys.exit(1)

    baseline_weights_path = layout.checkpoint_path(backbone)
    logger.info(f"Target PyTorch Device: {device}")
    logger.info(
        f"Selected Baseline Backbone: {label(backbone)} ({baseline_weights_path})"
    )
    logger.info(
        f"Beginning Qiskit QTL sweep ({arguments.ansatz} embedding, "
        f"{arguments.block} block, re-uploading {arguments.reupload}, "
        f"{DEFAULT_N_QUBITS} qubits, {DEFAULT_N_LAYERS} layers, circuit learning "
        f"rate {arguments.quantum_lr or DEFAULT_LEARNING_RATE:g}) across "
        f"{len(seeds)} seeds using SPSA gradients..."
    )
    logger.warning(
        "SPSA gradients are a stochastic approximation, not the exact "
        "parameter-shift gradient used for correctness testing. This trades "
        "gradient fidelity for tractable runtime at this circuit depth."
    )

    feature_extractor = load_baseline_backbone(baseline_weights_path, device)

    raw_loader_manager = OasisDataLoader(batch_size=DEFAULT_BATCH_SIZE)
    raw_train_loader = raw_loader_manager.get_data_loader("train")
    raw_val_loader = raw_loader_manager.get_data_loader("val")

    logger.info("Extracting and caching training embeddings from baseline backbone...")
    train_features, train_labels = FeatureCacheManager.extract_features(
        feature_extractor=feature_extractor,
        data_loader=raw_train_loader,
        device=device,
    )
    logger.info(
        "Extracting and caching validation embeddings from baseline backbone..."
    )
    val_features, val_labels = FeatureCacheManager.extract_features(
        feature_extractor=feature_extractor,
        data_loader=raw_val_loader,
        device=device,
    )

    train_loader = FeatureCacheManager.create_cached_loader(
        features=train_features,
        labels=train_labels,
        batch_size=DEFAULT_BATCH_SIZE,
        shuffle=True,
    )
    val_loader = FeatureCacheManager.create_cached_loader(
        features=val_features,
        labels=val_labels,
        batch_size=DEFAULT_BATCH_SIZE,
        shuffle=False,
    )

    logger.info(
        f"Beginning fast in-memory Qiskit QTL sweep across {len(seeds)} seeds..."
    )

    for seed in seeds:
        spec = build_qiskit_qtl_spec(
            seed,
            backbone,
            ansatz=arguments.ansatz,
            block=arguments.block,
            reupload=arguments.reupload,
            quantum_lr=arguments.quantum_lr,
        )

        if layout.is_done(spec):
            logger.info(
                f"Checkpoint already exists for {label(spec)} at "
                f"{layout.checkpoint_path(spec)}. Skipping execution."
            )
            continue

        train_qiskit_qtl_run(
            spec,
            feature_extractor=feature_extractor,
            train_loader=train_loader,
            val_loader=val_loader,
            layout=layout,
            logger=logger,
            device=device,
        )

    logger.info("Qiskit Quantum Transfer Learning multi-seed sweep complete.")


if __name__ == "__main__":
    main()
