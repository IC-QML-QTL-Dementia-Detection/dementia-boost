"""Tests for the split integrity guard and the fold-aware data loader.

Regression coverage
-------------------
- Nothing checked, after the split or before loading, that the slices on disk
  were disjoint and matched the split that was meant to be written, so a stale
  directory could be trained on silently.
- `OasisDataset` listed files in filesystem order.
"""

import json
import shutil
from pathlib import Path

import pytest
import torch
from conftest import subject_name
from torch.utils.data import RandomSampler, SequentialSampler

from dementia_boost.data.data_loader import OasisDataLoader
from dementia_boost.data.dataset import OasisDataset
from dementia_boost.data.split_guards import SplitIntegrityError, verify_split_layout
from dementia_boost.data.split_manifest import MANIFEST_NAME, read_split_id


def _edit_manifest(root: Path, edit) -> None:
    """Rewrites the manifest under `root` through `edit(manifest)`."""
    path = root / MANIFEST_NAME
    manifest = json.loads(path.read_text())
    edit(manifest)
    path.write_text(json.dumps(manifest))


class TestVerifySplitLayout:
    """Validates the checks of `verify_split_layout` against the manifest."""

    def test_clean_layout_passes(self, tmp_path: Path, make_layout) -> None:
        """A layout that matches its manifest is accepted."""
        make_layout(tmp_path)
        verify_split_layout(str(tmp_path))

    def test_missing_manifest_raises_file_not_found(self, tmp_path: Path) -> None:
        """Without a manifest the layout cannot be verified, so it is refused."""
        with pytest.raises(FileNotFoundError, match="split_manifest"):
            verify_split_layout(str(tmp_path))

    def test_subject_in_dev_and_test_raises_with_its_id(
        self, tmp_path: Path, make_layout
    ) -> None:
        """A dev subject also present in test is reported by ID."""
        make_layout(tmp_path)
        stale = tmp_path / "dev" / "OAS2_0001_MR1_mpr-1.pt"
        shutil.copy(stale, tmp_path / "test" / stale.name)

        with pytest.raises(SplitIntegrityError, match="OAS2_0001"):
            verify_split_layout(str(tmp_path))

    def test_file_in_the_wrong_directory_raises(
        self, tmp_path: Path, make_layout
    ) -> None:
        """A file in another directory than the manifest says is refused."""
        make_layout(tmp_path)
        moved = tmp_path / "test" / "OAS2_0007_MR1_mpr-1.pt"
        shutil.move(moved, tmp_path / "dev" / moved.name)

        with pytest.raises(SplitIntegrityError, match="OAS2_0007"):
            verify_split_layout(str(tmp_path))

    def test_subject_unknown_to_the_manifest_raises(
        self, tmp_path: Path, make_layout
    ) -> None:
        """A file of a subject the manifest never assigned is refused."""
        make_layout(tmp_path)
        torch.save((torch.randn(1, 8, 8), 0), tmp_path / "dev" / "OAS2_0099_MR1_x.pt")

        with pytest.raises(SplitIntegrityError, match="OAS2_0099"):
            verify_split_layout(str(tmp_path))

    def test_missing_file_raises(self, tmp_path: Path, make_layout) -> None:
        """A subject with fewer files than the manifest records is refused."""
        make_layout(tmp_path)
        (tmp_path / "dev" / "OAS2_0005_MR2_mpr-1.pt").unlink()

        with pytest.raises(SplitIntegrityError, match="OAS2_0005"):
            verify_split_layout(str(tmp_path))

    def test_subject_in_two_folds_raises(self, tmp_path: Path, make_layout) -> None:
        """A subject listed in two validation folds is refused."""
        make_layout(tmp_path)
        _edit_manifest(tmp_path, lambda m: m["folds"][1].append("OAS2_0003"))

        with pytest.raises(SplitIntegrityError, match="OAS2_0003"):
            verify_split_layout(str(tmp_path))

    def test_test_subject_in_a_fold_raises(self, tmp_path: Path, make_layout) -> None:
        """A test subject listed as validating in a fold is refused."""
        make_layout(tmp_path)
        _edit_manifest(tmp_path, lambda m: m["folds"][0].append("OAS2_0007"))

        with pytest.raises(SplitIntegrityError, match="OAS2_0007"):
            verify_split_layout(str(tmp_path))

    def test_fold_with_one_class_raises(self, tmp_path: Path, make_layout) -> None:
        """A fold whose validation cohort holds a single class is refused."""
        make_layout(tmp_path, folds=[[3, 5], [4, 6]])

        with pytest.raises(SplitIntegrityError, match="fold 0"):
            verify_split_layout(str(tmp_path))


def test_read_split_id_returns_the_id_in_the_manifest(
    tmp_path: Path, make_layout
) -> None:
    """Runs record the split they were trained on, read from the manifest."""
    manifest = make_layout(tmp_path)

    assert read_split_id(str(tmp_path)) == manifest["split_id"]


class TestOasisDataLoaderFolds:
    """Validates cohort selection per fold and the integrity check of the loader."""

    @pytest.fixture
    def loader(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> OasisDataLoader:
        """A loader pointing at an empty temporary results directory."""
        monkeypatch.setattr(OasisDataLoader, "RESULTS_PATH", str(tmp_path))
        return OasisDataLoader(batch_size=4)

    @pytest.mark.parametrize(
        ("fold", "train", "val"), [(0, [1, 2, 5, 6], [3, 4]), (1, [1, 2, 3, 4], [5, 6])]
    )
    def test_fold_yields_exactly_its_subjects(
        self,
        tmp_path: Path,
        make_layout,
        loader: OasisDataLoader,
        fold: int,
        train: list[int],
        val: list[int],
    ) -> None:
        """Fold i trains on every dev subject outside fold i, validates on fold
        i, and tests on the shared test cohort; nothing else is loaded."""
        make_layout(tmp_path)

        def subjects(cohort: str) -> set[str]:
            return set(loader.get_subject_ids(cohort, fold))

        assert subjects("train") == {subject_name(n) for n in train}
        assert subjects("val") == {subject_name(n) for n in val}
        assert subjects("test") == {subject_name(n) for n in (7, 8)}
        sizes = {
            cohort: len(loader.get_data_loader(cohort, fold).dataset)  # type: ignore[arg-type]
            for cohort in ("train", "val", "test")
        }
        assert sizes == {"train": 8, "val": 4, "test": 4}

    def test_only_train_is_shuffled(
        self, tmp_path: Path, make_layout, loader: OasisDataLoader
    ) -> None:
        """Training shuffles; validation and test keep a fixed order."""
        make_layout(tmp_path)
        assert isinstance(loader.get_data_loader("train", 0).sampler, RandomSampler)
        assert isinstance(loader.get_data_loader("val", 0).sampler, SequentialSampler)
        assert isinstance(loader.get_data_loader("test").sampler, SequentialSampler)

    @pytest.mark.parametrize(
        ("cohort", "fold", "message"),
        [("holdout", 0, "cohort"), ("train", None, "fold"), ("val", 2, "fold")],
    )
    def test_unknown_cohort_or_fold_raises(
        self,
        tmp_path: Path,
        make_layout,
        loader: OasisDataLoader,
        cohort: str,
        fold: int | None,
        message: str,
    ) -> None:
        """A cohort outside train, val, and test, or a training or validation
        cohort without a fold of the manifest, is rejected."""
        make_layout(tmp_path)
        with pytest.raises(ValueError, match=message):
            loader.get_data_loader(cohort, fold)

    def test_leaky_layout_is_refused(
        self, tmp_path: Path, make_layout, loader: OasisDataLoader
    ) -> None:
        """A subject in both dev and test stops the loader, naming the subject."""
        make_layout(tmp_path)
        stale = tmp_path / "dev" / "OAS2_0003_MR1_mpr-1.pt"
        shutil.copy(stale, tmp_path / "test" / stale.name)

        with pytest.raises(SplitIntegrityError, match="OAS2_0003"):
            loader.get_data_loader("train", 0)

    def test_layout_that_disagrees_with_manifest_is_refused(
        self, tmp_path: Path, make_layout, loader: OasisDataLoader
    ) -> None:
        """A missing exam file stops the loader even if no subject is shared."""
        make_layout(tmp_path)
        (tmp_path / "test" / "OAS2_0007_MR1_mpr-1.pt").unlink()

        with pytest.raises(SplitIntegrityError, match="OAS2_0007"):
            loader.get_data_loader("test")

    def test_missing_manifest_is_refused(
        self, tmp_path: Path, make_layout, loader: OasisDataLoader
    ) -> None:
        """Slices without a manifest cannot be verified, so they are refused."""
        make_layout(tmp_path)
        (tmp_path / MANIFEST_NAME).unlink()

        with pytest.raises(FileNotFoundError):
            loader.get_data_loader("train", 0)


def test_dataset_lists_files_in_sorted_order(tmp_path: Path) -> None:
    """Sample order must not depend on the filesystem listing order."""
    names = [f"s_{i:02d}.pt" for i in (7, 2, 11, 0, 9, 4, 1, 10, 5, 3, 8, 6)]
    for name in names:
        torch.save((torch.zeros(1, 4, 4), 0), tmp_path / name)

    dataset = OasisDataset(directory_path=str(tmp_path))

    assert [Path(p).name for p in dataset.file_list] == sorted(names)
