"""Data loading pipeline and custom normalization transforms for OASIS-2 NIfTI data.

This module provides the `OasisDataLoader` factory class to instantiate PyTorch
`DataLoader` objects for serialized NIfTI slice tensors, applying resizing and
min-max normalization.
"""

import os

import torch
from torch import Tensor
from torch.utils.data import DataLoader
from torchvision import transforms

from dementia_boost.data.dataset import OasisDataset
from dementia_boost.data.split import COHORT_NAMES, DEV_DIRECTORY, TEST_DIRECTORY
from dementia_boost.data.split_guards import verify_split_layout
from dementia_boost.data.split_manifest import fold_split_of


class OasisDataLoader:
    """Data loader factory for the processed NIfTI slice tensors.

    Loads pre-processed serialized tensors (`.pt`) written by
    `OasisDataProcessor` (`dev/` and `test/`), selects the subjects of a fold's
    cohort from the split manifest, and applies the resize and normalization
    transforms.

    Attributes:
        RESULTS_PATH: Base directory where processed data is stored.
            Defaults to "./data/results".
    """

    RESULTS_PATH = "./data/results"

    def __init__(self, batch_size: int = 4) -> None:
        """Initializes the loader with the specified batch size.

        Args:
            batch_size: The number of samples per batch to load. Defaults to 4.
        """
        self._batch_size = batch_size

    def get_data_loader(
        self,
        cohort: str = "train",
        fold: int | None = None,
        shuffle: bool | None = None,
    ) -> DataLoader:
        """Creates and returns a PyTorch DataLoader for a cohort of a fold.

        The test cohort is `RESULTS_PATH/test/`, shared by every fold. The
        training and validation cohorts of fold i are the files of
        `RESULTS_PATH/dev/` whose subjects train or validate in fold i, as the
        manifest records. Before returning, the whole layout and the folds are
        verified against `split_manifest.json`, so a stale or leaky layout is
        never loaded.

        Args:
            cohort: One of "train", "val", or "test". Defaults to "train".
            fold: The fold, required for "train" and "val" and ignored for
                "test".
            shuffle: Whether to shuffle the slices at every pass. If None,
                only the training cohort is shuffled. False reads them in
                sorted file order.

        Returns:
            A PyTorch DataLoader configured with the dataset, batch size,
            shuffling, and memory pinning.

        Raises:
            ValueError: If `cohort` is not one of the three cohort names, or a
                training or validation cohort is asked for without a valid
                fold.
            FileNotFoundError: If the slices are missing, or the split manifest
                does not exist.
            SplitIntegrityError: If the slices do not match the manifest or the
                folds are not a valid scheme.
        """
        directory, subjects = self._resolve(cohort, fold)
        use_pin_memory = torch.cuda.is_available() or torch.backends.mps.is_available()

        dataset = OasisDataset(
            directory_path=directory,
            transform=self._get_nifti_transform(),
            subjects=subjects,
        )

        return DataLoader(
            dataset,
            batch_size=self._batch_size,
            shuffle=cohort == "train" if shuffle is None else shuffle,
            pin_memory=use_pin_memory,
        )

    def get_subject_ids(self, cohort: str, fold: int | None = None) -> list[str]:
        """Lists the subject of every slice of a cohort, in loading order.

        The validation and test loaders do not shuffle, so this is the order of
        the labels and probabilities an evaluation produces.

        Args:
            cohort: One of "train", "val", or "test".
            fold: The fold, required for "train" and "val" and ignored for
                "test".

        Returns:
            One Subject ID per slice.

        Raises:
            ValueError: As for `get_data_loader`.
        """
        directory, subjects = self._resolve(cohort, fold)
        return OasisDataset(directory, subjects=subjects).subject_ids()

    def evaluation_loaders(self, fold: int) -> dict[str, DataLoader]:
        """Returns the loaders a fold's checkpoints are evaluated on.

        Args:
            fold: The fold.

        Returns:
            The fold's validation loader under "val" and the shared test loader
            under "test", neither shuffled.
        """
        return {
            "val": self.get_data_loader("val", fold),
            "test": self.get_data_loader("test"),
        }

    def evaluation_subjects(self, fold: int) -> dict[str, list[str]]:
        """Lists the subject of every slice of `evaluation_loaders(fold)`.

        Args:
            fold: The fold.

        Returns:
            Per cohort ("val", "test"), one Subject ID per slice in loading
            order.
        """
        return {
            "val": self.get_subject_ids("val", fold),
            "test": self.get_subject_ids("test"),
        }

    def _resolve(self, cohort: str, fold: int | None) -> tuple[str, list[str] | None]:
        """Finds the directory and the subjects of a cohort of a fold.

        Args:
            cohort: One of "train", "val", or "test".
            fold: The fold, required for "train" and "val".

        Returns:
            The directory to read and the subjects to keep (`None` for all).

        Raises:
            ValueError: If the cohort is unknown or the fold is missing or out
                of range.
            FileNotFoundError: If the directory is missing or empty, or the
                manifest does not exist.
            SplitIntegrityError: If the layout does not match the manifest.
        """
        if cohort not in COHORT_NAMES:
            raise ValueError(
                f"Unknown cohort {cohort!r}; expected one of {COHORT_NAMES}"
            )
        name = TEST_DIRECTORY if cohort == "test" else DEV_DIRECTORY
        directory = os.path.join(self.RESULTS_PATH, name)
        if not os.path.exists(directory) or not os.listdir(directory):
            raise FileNotFoundError(
                f"Processed NIfTI data not found at {directory}. "
                "Run OasisDataProcessor().process_and_save() first."
            )
        manifest = verify_split_layout(self.RESULTS_PATH)
        if cohort == "test":
            return directory, None

        n_folds = len(manifest["folds"])
        if fold is None or not 0 <= fold < n_folds:
            raise ValueError(
                f"The {cohort} cohort needs a fold from 0 to {n_folds - 1}, "
                f"got {fold!r}."
            )
        split = fold_split_of(manifest).fold(fold)
        return directory, split.train if cohort == "train" else split.val

    def _get_nifti_transform(self) -> transforms.Compose:
        """Defines the transformation pipeline for raw NIfTI float tensors.

        The pipeline consists of:
        1. Resizing to 128x128 pixels (with antialiasing enabled).
        2. Min-max normalization to [0.0, 1.0] (per-image).
        3. Standard normalization with mean=0.5 and std=0.5 to map to [-1.0, 1.0].

        Returns:
            A composed torchvision transform pipeline.
        """
        return transforms.Compose(
            [
                transforms.Resize((128, 128), antialias=True),
                MinMaxNormalize(),
                transforms.Normalize(mean=[0.5], std=[0.5]),
            ]
        )


class MinMaxNormalize:
    """Transform that scales medical image tensors dynamically to [0.0, 1.0].

    This transform operates on a per-image basis (per-sample scaling) to preserve
    local tissue contrast. If the dynamic range is negligible (< 1e-6), the
    input tensor is returned unchanged to prevent division by zero.
    """

    def __call__(self, tensor: Tensor) -> Tensor:
        """Applies min-max scaling to the input tensor.

        Args:
            tensor: Input image tensor of arbitrary dimensions.

        Returns:
            Scaled tensor with values normalized to [0.0, 1.0] if dynamic range
            permits; otherwise, the original tensor.
        """
        min_val = tensor.min()
        max_val = tensor.max()

        if max_val - min_val > 1e-6:
            return (tensor - min_val) / (max_val - min_val)
        return tensor
