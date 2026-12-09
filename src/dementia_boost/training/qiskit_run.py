"""Training of one Qiskit QTL run from its specification.

The Qiskit training script and the study runner both train through
`train_qiskit_qtl_run`, so a run trains the same way whichever entry point
started it. The head is built from the spec (qubits, layers, embedding,
Ansatz, re-uploading, SPSA step, seed), and `build_qiskit_qtl_spec` gives the
reference configuration of the base paper (6 qubits, 4 layers, Adam 1e-4,
StepLR 0.75 every 10 epochs, batch 64, 100 epochs, loss-level SPSA) with any
field replaced by name.
"""

import dataclasses
from logging import Logger
from typing import Any

import torch
import torch.nn as nn
from qiskit.primitives import BaseEstimatorV2
from torch.utils.data import DataLoader

from dementia_boost.core.identity import Paradigm, RunSpec, label, run_id
from dementia_boost.core.layout import ResultsLayout
from dementia_boost.core.reproducibility import set_seed
from dementia_boost.models.builder import assemble_dementia_classifier
from dementia_boost.models.quantum_cnn import (
    DEFAULT_BLOCK,
    DEFAULT_EMBEDDING,
    QiskitQuantumClassifierHead,
    resolve_qiskit_estimator,
)
from dementia_boost.models.quantum_cnn.qiskit_layer import DEFAULT_SPSA_EPSILON
from dementia_boost.telemetry.metrics import TrainingHistory
from dementia_boost.training.optimization import build_optimizer, build_scheduler
from dementia_boost.training.trainer import BaselineTrainer

DEFAULT_EPOCHS: int = 100
DEFAULT_BATCH_SIZE: int = 64
DEFAULT_LEARNING_RATE: float = 1e-4
DEFAULT_LR_STEP_SIZE: int = 10
DEFAULT_LR_GAMMA: float = 0.75
DEFAULT_FEATURE_DIM: int = 2304
DEFAULT_N_QUBITS: int = 6
DEFAULT_N_LAYERS: int = 4
DEFAULT_GRADIENT_METHOD: str = "spsa_loss_level"
DEFAULT_EVAL_EVERY: int = 1


def build_qiskit_qtl_spec(seed: int, backbone: RunSpec, **fields: Any) -> RunSpec:
    """Builds the specification of one Qiskit QTL run on a selected baseline.

    Starts from the reference configuration and replaces the fields given by
    name, so a study can vary any of them while the rest keep the values the
    existing results were trained with.

    Args:
        seed: Random seed of the run.
        backbone: Spec of the baseline run the head is built on; the head
            inherits its split and fold and takes its `run_id` as
            `backbone_id`.
        **fields: `RunSpec` fields to replace, for example `n_qubits=8` or
            `quantum_lr=1e-2`.

    Returns:
        The validated Qiskit QTL spec.

    Raises:
        TypeError: If a name in `fields` is not a `RunSpec` field.
        ValueError: If the resulting spec is not a valid Qiskit QTL spec.
    """
    reference = RunSpec(
        paradigm=Paradigm.QISKIT_QTL,
        embedding=DEFAULT_EMBEDDING,
        ansatz=DEFAULT_BLOCK,
        reupload=False,
        n_qubits=DEFAULT_N_QUBITS,
        n_layers=DEFAULT_N_LAYERS,
        lr=DEFAULT_LEARNING_RATE,
        lr_step_size=DEFAULT_LR_STEP_SIZE,
        lr_gamma=DEFAULT_LR_GAMMA,
        epochs=DEFAULT_EPOCHS,
        batch_size=DEFAULT_BATCH_SIZE,
        gradient=DEFAULT_GRADIENT_METHOD,
        spsa_epsilon=DEFAULT_SPSA_EPSILON,
        split_id=backbone.split_id,
        seed=seed,
        fold=backbone.fold,
        backbone_id=run_id(backbone),
    )
    return dataclasses.replace(reference, **fields)


def train_qiskit_qtl_run(
    spec: RunSpec,
    feature_extractor: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    layout: ResultsLayout,
    logger: Logger,
    device: torch.device,
    estimator: BaseEstimatorV2 | None = None,
    in_features: int = DEFAULT_FEATURE_DIM,
) -> TrainingHistory:
    """Trains one Qiskit QTL head on cached backbone features.

    Seeds every generator with the run seed, builds the head the spec
    describes with Glorot-initialised classical layers, trains it with the
    spec's optimizer and schedule, and saves the full classifier (backbone and
    head) as the run's checkpoint. Whether the run is already done is the
    caller's decision.

    Args:
        spec: The Qiskit QTL run specification.
        feature_extractor: The frozen backbone, saved with the head.
        train_loader: Loader of cached training features and labels, with the
            spec's batch size.
        val_loader: Loader of cached validation features and labels.
        layout: Where the checkpoint, history, and configuration are written.
        logger: Logger of the training progress.
        device: Device the head trains on.
        estimator: Qiskit Primitives V2 estimator executing the circuit. If
            None, resolves to Aer's noiseless state-vector `EstimatorV2`.
        in_features: Width of the cached features. Defaults to the LeNet
            backbone's 2304.

    Returns:
        The run's training history, as written next to its checkpoint.

    Raises:
        ValueError: If the spec does not define the qubits, layers, and SPSA
            step of the circuit.
    """
    if spec.n_qubits is None or spec.n_layers is None or spec.spsa_epsilon is None:
        raise ValueError(
            "A Qiskit QTL spec must define n_qubits, n_layers, and spsa_epsilon."
        )

    logger.info(f"=== Starting Qiskit QTL Experiment: {label(spec)} ===")
    set_seed(spec.seed)

    estimator = estimator if estimator is not None else resolve_qiskit_estimator()
    head = QiskitQuantumClassifierHead(
        in_features=in_features,
        n_qubits=spec.n_qubits,
        n_layers=spec.n_layers,
        spsa_epsilon=spec.spsa_epsilon,
        seed=spec.seed,
        estimator=estimator,
        embedding=spec.embedding or DEFAULT_EMBEDDING,
        block=spec.ansatz or DEFAULT_BLOCK,
        reupload=bool(spec.reupload),
    ).to(device)
    head.apply(QiskitQuantumClassifierHead.apply_glorot_init)

    full_model = assemble_dementia_classifier(
        feature_extractor=feature_extractor,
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
        extras={
            "torch_device": str(device),
            "estimator": type(estimator).__name__,
        },
    )

    history = trainer.train()
    logger.info(f"=== Completed Qiskit QTL Experiment: {label(spec)} ===\n")
    return history
