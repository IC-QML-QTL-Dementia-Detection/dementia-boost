"""Shared test fixtures."""

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import torch

from dementia_boost.core.identity import Paradigm, RunSpec
from dementia_boost.data.split import DEV_DIRECTORY, TEST_DIRECTORY, FoldSplit
from dementia_boost.data.split_manifest import (
    MANIFEST_NAME,
    build_manifest,
    write_manifest,
)

GOLDEN_CONFIG_ID = "317a01b743fb"
"""`config_id` of the reference Qiskit spec: angle embedding, paper Ansatz, 6
qubits, 4 layers, lr 1e-4, StepLR 10 / 0.75, 100 epochs, batch 64, loss-level
SPSA with step 0.01, split `a67d86da5bb4` (on any fold, seed, and backbone)."""

GOLDEN_RUN_ID = "23324f2289de"
"""`run_id` of the same spec at seed 3, fold 0, backbone `9bd3dd1a4c35`."""

_SPEC_DEFAULTS: dict[str, Any] = {
    "lr": 1e-3,
    "lr_step_size": 5,
    "lr_gamma": 0.5,
    "epochs": 2,
    "batch_size": 4,
    "split_id": "5192b1b7c0d3",
    "seed": 1,
    "fold": 0,
}
_HEAD_DEFAULTS: dict[Paradigm, dict[str, Any]] = {
    Paradigm.BASELINE: {},
    Paradigm.CTL: {"backbone_id": "c8375944e970"},
    Paradigm.QISKIT_QTL: {
        "embedding": "angle",
        "n_qubits": 2,
        "n_layers": 1,
        "gradient": "spsa",
        "spsa_epsilon": 0.1,
        "backbone_id": "c8375944e970",
    },
}


def build_spec(
    paradigm: Paradigm | str = Paradigm.BASELINE, **overrides: Any
) -> RunSpec:
    """Builds a valid `RunSpec` with small test defaults.

    Args:
        paradigm: The paradigm; its head fields get valid defaults.
        **overrides: Fields to replace.

    Returns:
        The validated spec.
    """
    paradigm = Paradigm(paradigm)
    return RunSpec(
        **{
            "paradigm": paradigm,
            **_SPEC_DEFAULTS,
            **_HEAD_DEFAULTS[paradigm],
            **overrides,
        }
    )


@pytest.fixture
def make_spec() -> Callable[..., RunSpec]:
    """Returns `build_spec`, for tests that need valid run specs."""
    return build_spec


DEFAULT_TRAIN_ONLY = [1, 2]
DEFAULT_FOLDS = [[3, 4], [5, 6]]
DEFAULT_TEST = [7, 8]
VISITS_PER_SUBJECT = 2


def subject_name(number: int) -> str:
    """Returns the canonical subject ID for a number, for example `OAS2_0003`."""
    return f"OAS2_{number:04d}"


@pytest.fixture
def make_layout() -> Callable[..., dict[str, Any]]:
    """Builds a consistent fold layout and manifest under a directory.

    The label of a subject is its number modulo 2, so groups of two or more
    consecutive subjects hold both classes. Each subject gets two `.pt` files,
    in `dev/` or `test/`. By default subjects 1 and 2 train in every fold,
    folds 0 and 1 validate on subjects 3, 4 and 5, 6, and the test cohort is
    7, 8; so fold 0 trains on 1, 2, 5, 6.

    Returns:
        A function `make(root, folds=None, test=None, train_only=None,
        image_size=8)` that writes the files and `split_manifest.json` under
        `root` and returns the manifest.
    """

    def make(
        root: Path,
        folds: list[list[int]] | None = None,
        test: list[int] | None = None,
        train_only: list[int] | None = None,
        image_size: int = 8,
    ) -> dict[str, Any]:
        folds = DEFAULT_FOLDS if folds is None else folds
        test = DEFAULT_TEST if test is None else test
        train_only = DEFAULT_TRAIN_ONLY if train_only is None else train_only
        dev = [*train_only, *(n for fold in folds for n in fold)]
        labels = {subject_name(n): n % 2 for n in [*dev, *test]}
        counts = {subject: VISITS_PER_SUBJECT for subject in labels}
        for name, numbers in ((DEV_DIRECTORY, dev), (TEST_DIRECTORY, test)):
            directory = root / name
            directory.mkdir(parents=True, exist_ok=True)
            for number in numbers:
                subject = subject_name(number)
                for visit in range(1, VISITS_PER_SUBJECT + 1):
                    torch.save(
                        (torch.randn(1, image_size, image_size), labels[subject]),
                        directory / f"{subject}_MR{visit}_mpr-1.pt",
                    )
        scheme = FoldSplit(
            test=sorted(subject_name(n) for n in test),
            folds=[sorted(subject_name(n) for n in fold) for fold in folds],
            train_only=sorted(subject_name(n) for n in train_only),
        )
        manifest = build_manifest(
            scheme=scheme,
            labels=labels,
            file_counts=counts,
            excluded={},
            skipped_files=[],
            seed=0,
            test_ratio=0.3,
            manual_train_ids=[],
            manual_test_ids=[],
        )
        write_manifest(str(root / MANIFEST_NAME), manifest)
        return manifest

    return make
