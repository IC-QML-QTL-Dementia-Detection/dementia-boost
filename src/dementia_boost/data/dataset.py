"""PyTorch Dataset implementation for OASIS-2 MRI tensors.

This module defines `OasisDataset` for loading pre-extracted serialized PyTorch
tensors (`.pt`).
"""

import glob
import os
from collections.abc import Callable, Iterable

from torch import Tensor, load
from torch.utils.data import Dataset

from dementia_boost.data.cohort_audit import subject_of


class OasisDataset(Dataset):
    """PyTorch Dataset for loading pre-processed serialized tensor files.

    Loads `.pt` files containing pre-extracted central 2D axial slices paired
    with integer diagnostic labels from a target directory.

    Attributes:
        directory_path: Path to the directory containing `.pt` files.
        file_list: Sorted list of matching `.pt` filepaths in `directory_path`,
            so sample order does not depend on the filesystem; only the files
            of `subjects` when a subject filter is given.
        transform: Optional callable transform applied to the loaded tensor.
    """

    def __init__(
        self,
        directory_path: str,
        transform: Callable | None = None,
        subjects: Iterable[str] | None = None,
    ) -> None:
        """Initializes the dataset from a directory of tensor files.

        Args:
            directory_path: Path to the directory containing `.pt` files.
            transform: Optional callable transform to apply to the data.
            subjects: If given, only the files of these subjects are used, for
                example one fold's validation subjects out of `dev/`.
        """
        self.directory_path = directory_path
        files = sorted(glob.glob(os.path.join(directory_path, "*.pt")))
        if subjects is not None:
            wanted = set(subjects)
            files = [f for f in files if subject_of(os.path.basename(f)) in wanted]
        self.file_list = files
        self.transform = transform

    def subject_ids(self) -> list[str]:
        """Lists the subject of every sample, in sample order.

        Returns:
            One Subject ID per `.pt` file, for example `OAS2_0001`.
        """
        return [subject_of(os.path.basename(path)) for path in self.file_list]

    def __len__(self) -> int:
        """Returns the total number of samples in the dataset.

        Returns:
            The number of `.pt` files discovered in `directory_path`.
        """
        return len(self.file_list)

    def __getitem__(self, idx: int) -> tuple[Tensor, int]:
        """Retrieves the image tensor and label at the specified index.

        Args:
            idx: The integer index of the item to retrieve.

        Returns:
            A tuple containing the transformed image tensor and its integer
            label.
        """
        file_path = self.file_list[idx]

        img, target = load(file_path, weights_only=True)

        if self.transform:
            img = self.transform(img)

        return img, target
