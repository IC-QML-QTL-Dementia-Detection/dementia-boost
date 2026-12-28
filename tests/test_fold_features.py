"""Tests for the per-fold backbone and cached features of the transfer heads.

A head of fold i must be trained on fold i's backbone and on features of fold
i's training and validation cohorts; mixing folds would put validation
subjects into training.
"""

import json
import logging
from pathlib import Path

import pytest
import torch
from conftest import build_spec

from dementia_boost.core.identity import RunSpec, config_id, run_id
from dementia_boost.core.layout import ResultsLayout
from dementia_boost.data.data_loader import OasisDataLoader
from dementia_boost.models.classical_cnn import (
    ClassicalClassifierHead,
    DementiaClassifier,
    LeNetFeatureExtractor,
)
from dementia_boost.telemetry.metrics import MetricsAnalyzer, TrainingHistory
from dementia_boost.training.fold_features import FoldFeatureCache

FEATURE_DIM = 2304


def _baselines(layout: ResultsLayout, split_id: str) -> dict[int, RunSpec]:
    """Writes one evaluated baseline per fold and returns them by fold."""
    specs = {
        fold: build_spec("baseline", fold=fold, seed=fold, split_id=split_id)
        for fold in (0, 1)
    }
    for fold, spec in specs.items():
        torch.manual_seed(fold)
        model = DementiaClassifier(
            feature_extractor=LeNetFeatureExtractor(),
            classifier_head=ClassicalClassifierHead(use_sigmoid=False),
        )
        checkpoint = Path(layout.checkpoint_path(spec))
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), checkpoint)
        Path(layout.history_path(spec)).parent.mkdir(parents=True, exist_ok=True)
        MetricsAnalyzer.save_history(
            TrainingHistory(spec=spec, epochs=[], extras={}),
            layout.history_path(spec),
        )
    results = Path(layout.metrics_path("baseline", config_id(specs[0]), "val"))
    results.parent.mkdir(parents=True, exist_ok=True)
    results.write_text(
        json.dumps(
            {
                "cohort": "val",
                "individual_runs": [
                    {
                        "run_id": run_id(spec),
                        "fold": fold,
                        "seed": spec.seed,
                        "auc": 0.7,
                        "f1_score": 0.5,
                        "log_loss": 0.6,
                    }
                    for fold, spec in specs.items()
                ],
            }
        )
    )
    return specs


@pytest.fixture
def setup(tmp_path: Path, make_layout, monkeypatch: pytest.MonkeyPatch):
    """A two-fold layout of 128x128 slices with an evaluated baseline per fold."""
    manifest = make_layout(tmp_path, image_size=128)
    monkeypatch.setattr(OasisDataLoader, "RESULTS_PATH", str(tmp_path))
    layout = ResultsLayout(str(tmp_path / "results"))
    backbones = _baselines(layout, manifest["split_id"])
    cache = FoldFeatureCache(
        layout,
        OasisDataLoader(batch_size=4),
        torch.device("cpu"),
        logging.getLogger("test_fold_features"),
    )
    return cache, backbones


def test_each_fold_gets_its_backbone_and_its_cohorts(setup) -> None:
    """Fold i's features come from fold i's backbone and cohorts: 8 training
    and 4 validation slices in the fixture, the backbone's own features."""
    cache, backbones = setup

    for fold in (0, 1):
        features = cache.get(fold)
        assert features.backbone == backbones[fold]
        assert features.train_features.shape == (8, FEATURE_DIM)
        assert features.val_features.shape == (4, FEATURE_DIM)

    assert not torch.equal(cache.get(0).val_features, cache.get(1).val_features)


def test_features_are_extracted_once_per_fold(setup) -> None:
    """A fold's features are kept, so every run of the fold reuses them."""
    cache, _ = setup
    assert cache.get(0) is cache.get(0)


def test_features_do_not_depend_on_the_generator_state(setup) -> None:
    """Two processes cache a fold's rows in the same order, whatever ran
    before the extraction, so a run's seed alone fixes its batches."""
    cache, _ = setup
    other = FoldFeatureCache(cache.layout, cache.data, cache.device, cache.logger)

    torch.manual_seed(1)
    first = cache.get(0)
    torch.manual_seed(2)
    second = other.get(0)

    assert torch.equal(first.train_features, second.train_features)
    assert torch.equal(first.train_labels, second.train_labels)


def test_loaders_follow_the_requested_batch_size(setup) -> None:
    """Loaders are built per run at the run's batch size; training shuffles."""
    cache, _ = setup
    train, val = cache.get(0).loaders(batch_size=3)
    assert (train.batch_size, val.batch_size) == (3, 3)
    assert sum(len(labels) for _, labels in val) == 4


def test_a_backbone_of_another_split_is_refused(
    tmp_path: Path, make_layout, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Heads on a backbone trained on another split would test on subjects
    the backbone trained on, so the mismatch stops the run."""
    make_layout(tmp_path, image_size=128)
    monkeypatch.setattr(OasisDataLoader, "RESULTS_PATH", str(tmp_path))
    layout = ResultsLayout(str(tmp_path / "results"))
    _baselines(layout, "otherotherxx")
    cache = FoldFeatureCache(
        layout,
        OasisDataLoader(batch_size=4),
        torch.device("cpu"),
        logging.getLogger("test_fold_features"),
    )

    with pytest.raises(ValueError, match="split"):
        cache.backbone(0)
