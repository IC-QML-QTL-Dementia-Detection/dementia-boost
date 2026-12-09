"""Tests for the training of one Qiskit QTL run from its specification.

Covers the two promises the grid runner depends on: the default spec is the
reference configuration the existing script trained, so its stored results
keep their ID, and the head is built from the spec, so every cell of a grid
over qubits, layers, blocks, and re-uploading trains the circuit it names.
"""

import dataclasses
import itertools
from pathlib import Path

import pytest
import torch
import torch.nn as nn
from conftest import build_spec
from torch.utils.data import DataLoader, TensorDataset

from dementia_boost.core.identity import Paradigm, config_id
from dementia_boost.core.layout import ResultsLayout
from dementia_boost.models.quantum_cnn import DEFAULT_BLOCK, QiskitQuantumClassifierHead
from dementia_boost.telemetry.logger import setup_logger
from dementia_boost.training.optimization import CIRCUIT_GROUP
from dementia_boost.training.qiskit_run import (
    build_qiskit_qtl_spec,
    train_qiskit_qtl_run,
)

IN_FEATURES: int = 4
NUM_SAMPLES: int = 8
BATCH_SIZE: int = 4


def _loader(shuffle: bool) -> DataLoader:
    """A small loader of random features with both classes."""
    generator = torch.Generator().manual_seed(0)
    features = torch.randn(NUM_SAMPLES, IN_FEATURES, generator=generator)
    labels = torch.tensor([0.0, 1.0] * (NUM_SAMPLES // 2))
    return DataLoader(
        TensorDataset(features, labels), batch_size=BATCH_SIZE, shuffle=shuffle
    )


def test_default_spec_is_the_reference_configuration() -> None:
    """The defaults give the configuration the existing script trained on the
    full dataset (`ed2f03b85c3f` on that backbone and split), so moving them
    into the library keeps every stored result under its ID."""
    spec = build_qiskit_qtl_spec(seed=3, backbone=build_spec(Paradigm.BASELINE))
    spec = dataclasses.replace(
        spec, backbone_id="9bd3dd1a4c35", split_id="a67d86da5bb4"
    )
    assert config_id(spec) == "ed2f03b85c3f"


def test_spec_fields_override_the_defaults() -> None:
    """A field passed by name replaces its default; the rest stay."""
    spec = build_qiskit_qtl_spec(
        seed=0, backbone=build_spec(Paradigm.BASELINE), n_qubits=8, quantum_lr=1e-2
    )
    reference = build_qiskit_qtl_spec(seed=0, backbone=build_spec(Paradigm.BASELINE))
    assert (spec.n_qubits, spec.quantum_lr) == (8, 1e-2)
    assert dataclasses.replace(spec, n_qubits=6, quantum_lr=None) == reference


@pytest.mark.parametrize(
    ("n_qubits", "n_layers", "block", "reupload"),
    list(
        itertools.product(
            [2, 3], [1, 2], [DEFAULT_BLOCK, "hardware_efficient_ring"], [False, True]
        )
    ),
)
def test_every_grid_cell_trains_the_circuit_its_spec_names(
    tmp_path: Path, n_qubits: int, n_layers: int, block: str, reupload: bool
) -> None:
    """Each cell trains one epoch and saves a checkpoint whose head loads
    strictly into a head built from the spec, so a run that ignored the
    spec's qubits, layers, or block (weight counts differ) would fail here."""
    spec = build_qiskit_qtl_spec(
        seed=0,
        backbone=build_spec(Paradigm.BASELINE),
        n_qubits=n_qubits,
        n_layers=n_layers,
        block=block,
        reupload=reupload,
        epochs=1,
        batch_size=BATCH_SIZE,
    )
    layout = ResultsLayout(str(tmp_path))

    history = train_qiskit_qtl_run(
        spec,
        feature_extractor=nn.Identity(),
        train_loader=_loader(shuffle=True),
        val_loader=_loader(shuffle=False),
        layout=layout,
        logger=setup_logger("test_qiskit_run"),
        device=torch.device("cpu"),
        in_features=IN_FEATURES,
    )

    assert history.spec == spec
    (groups,) = [record.groups for record in history.epochs]
    assert groups is not None and CIRCUIT_GROUP in groups
    assert layout.is_done(spec)

    state = torch.load(layout.checkpoint_path(spec), weights_only=True)
    head_state = {
        key.removeprefix("classifier_head."): value
        for key, value in state.items()
        if key.startswith("classifier_head.")
    }
    expected = QiskitQuantumClassifierHead(
        in_features=IN_FEATURES,
        n_qubits=n_qubits,
        n_layers=n_layers,
        block=block,
        reupload=reupload,
    )
    expected.load_state_dict(head_state, strict=True)
