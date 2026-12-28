"""The backbone and cached features of each fold, for the transfer heads.

A transfer head of fold i trains on fold i's backbone (the baseline selected on
fold i's validation cohort) and on that backbone's features of fold i's
training and validation cohorts. `FoldFeatureCache` selects each fold's
backbone, checks that it was trained on the split on disk, and extracts the
features once per fold and process, so every run of the fold reuses them.
"""

from dataclasses import dataclass
from logging import Logger

import torch
import torch.nn as nn
from torch import Tensor
from torch.utils.data import DataLoader

from dementia_boost.core.identity import RunSpec, label
from dementia_boost.core.layout import ResultsLayout
from dementia_boost.data.data_loader import OasisDataLoader
from dementia_boost.data.embedding_cache import FeatureCacheManager
from dementia_boost.data.split_manifest import read_split_id
from dementia_boost.models.builder import load_baseline_backbone
from dementia_boost.telemetry.selection import select_backbone


@dataclass(frozen=True)
class FoldFeatures:
    """A fold's backbone and its features of the fold's cohorts.

    Attributes:
        backbone: Spec of the fold's selected baseline run.
        feature_extractor: The frozen backbone, saved with every head.
        train_features: Features of the fold's training slices.
        train_labels: Labels of the fold's training slices.
        val_features: Features of the fold's validation slices.
        val_labels: Labels of the fold's validation slices.
    """

    backbone: RunSpec
    feature_extractor: nn.Module
    train_features: Tensor
    train_labels: Tensor
    val_features: Tensor
    val_labels: Tensor

    def loaders(self, batch_size: int) -> tuple[DataLoader, DataLoader]:
        """Builds the in-memory training and validation loaders.

        Args:
            batch_size: The run's batch size.

        Returns:
            The shuffled training loader and the ordered validation loader.
        """
        return (
            FeatureCacheManager.create_cached_loader(
                features=self.train_features,
                labels=self.train_labels,
                batch_size=batch_size,
                shuffle=True,
            ),
            FeatureCacheManager.create_cached_loader(
                features=self.val_features,
                labels=self.val_labels,
                batch_size=batch_size,
                shuffle=False,
            ),
        )


class FoldFeatureCache:
    """Selects each fold's backbone and extracts its features once.

    Attributes:
        layout: Where the baseline results and checkpoints are.
        data: Loader factory of the slices on disk.
        device: Device the features are extracted on.
        logger: Logger of the selection and extraction.
        baseline_configuration: The baseline `config_id` to select within, or
            None when exactly one baseline configuration has results.
    """

    def __init__(
        self,
        layout: ResultsLayout,
        data: OasisDataLoader,
        device: torch.device,
        logger: Logger,
        baseline_configuration: str | None = None,
    ) -> None:
        """Initializes an empty cache.

        Args:
            layout: Where the baseline results and checkpoints are.
            data: Loader factory of the slices on disk.
            device: Device the features are extracted on.
            logger: Logger of the selection and extraction.
            baseline_configuration: The baseline `config_id` to select within.
        """
        self.layout = layout
        self.data = data
        self.device = device
        self.logger = logger
        self.baseline_configuration = baseline_configuration
        self._backbones: dict[int, RunSpec] = {}
        self._features: dict[int, FoldFeatures] = {}

    def backbone(self, fold: int) -> RunSpec:
        """Selects the fold's backbone on its validation cohort, once.

        Args:
            fold: The fold.

        Returns:
            The spec of the fold's selected baseline run.

        Raises:
            FileNotFoundError: If no baseline has validation results.
            ValueError: If the selection fails, or the backbone was trained on
                another split than the one on disk.
        """
        if fold not in self._backbones:
            spec = select_backbone(self.layout, fold, self.baseline_configuration)
            split_id = read_split_id(self.data.RESULTS_PATH)
            if spec.split_id != split_id:
                raise ValueError(
                    f"The backbone of fold {fold} was trained on split "
                    f"{spec.split_id}, but the data on disk is split {split_id}. "
                    "Retrain the baselines."
                )
            self.logger.info(f"Fold {fold} backbone: {label(spec)}")
            self._backbones[fold] = spec
        return self._backbones[fold]

    def get(self, fold: int) -> FoldFeatures:
        """Returns the fold's backbone and features, extracting them once.

        The features are extracted in sorted file order, so the cached rows
        do not depend on the state of the random generators; the loaders
        shuffle them during training, under the run's seed.

        Args:
            fold: The fold.

        Returns:
            The fold's backbone, frozen extractor, and cohort features.

        Raises:
            FileNotFoundError: As for `backbone`, or if the slices are missing.
            ValueError: As for `backbone`.
        """
        if fold not in self._features:
            backbone = self.backbone(fold)
            extractor = load_baseline_backbone(
                self.layout.checkpoint_path(backbone), self.device
            )
            self.logger.info(f"Extracting the features of fold {fold}...")
            train_features, train_labels = FeatureCacheManager.extract_features(
                feature_extractor=extractor,
                data_loader=self.data.get_data_loader("train", fold, shuffle=False),
                device=self.device,
            )
            val_features, val_labels = FeatureCacheManager.extract_features(
                feature_extractor=extractor,
                data_loader=self.data.get_data_loader("val", fold),
                device=self.device,
            )
            self._features[fold] = FoldFeatures(
                backbone=backbone,
                feature_extractor=extractor,
                train_features=train_features,
                train_labels=train_labels,
                val_features=val_features,
                val_labels=val_labels,
            )
        return self._features[fold]
