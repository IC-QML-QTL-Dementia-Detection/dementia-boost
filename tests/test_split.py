"""Unit tests for the deterministic three-way subject split.

Regression coverage
-------------------
- The split read and reseeded the global NumPy RNG.
- Nothing checked that the cohorts were disjoint or contained both classes.

The cross-process check (the split depended on the per-process string hash
seed) runs through the ETL in `test_split_leak.py`.
"""

import itertools
import random

import numpy as np
import pytest

from dementia_boost.data.split import split_folds, split_subjects

FORCED_TRAIN = ["OAS2_0001", "OAS2_0002"]


def _labels(n: int) -> dict[str, int]:
    """Builds n subjects with alternating labels."""
    return {f"OAS2_{i:04d}": i % 2 for i in range(1, n + 1)}


class TestPartition:
    """Validates disjointness, coverage, and ordering."""

    @pytest.mark.parametrize(
        ("seed", "test_ratio", "val_ratio"),
        list(itertools.product([0, 1, 42, 99], [0.2, 0.3], [0.1, 0.2])),
    )
    def test_cohorts_are_disjoint_and_cover_all_subjects(
        self, seed: int, test_ratio: float, val_ratio: float
    ) -> None:
        """Every subject lands in exactly one cohort."""
        labels = _labels(40)
        split = split_subjects(labels, test_ratio, val_ratio, seed)
        parts = [set(split.train), set(split.val), set(split.test)]
        assert sum(len(p) for p in parts) == len(labels)
        assert set().union(*parts) == set(labels)

    def test_cohorts_are_sorted_lists(self) -> None:
        """Outputs are sorted so they can be hashed and compared directly."""
        split = split_subjects(_labels(30), 0.3, 0.2, 7)
        for cohort in (split.train, split.val, split.test):
            assert cohort == sorted(cohort)

    def test_sizes_follow_the_ratios(self) -> None:
        """Test is 30% of all subjects, val is 20% of the non-test subjects."""
        split = split_subjects(_labels(100), 0.3, 0.2, 0)
        assert len(split.test) == 30
        assert len(split.val) == 14
        assert len(split.train) == 56

    def test_both_classes_in_every_cohort(self) -> None:
        """Every cohort of a normal split holds both classes."""
        labels = _labels(40)
        split = split_subjects(labels, 0.3, 0.2, 3)
        for cohort in (split.train, split.val, split.test):
            assert {labels[s] for s in cohort} == {0, 1}

    def test_one_class_cohort_raises(self) -> None:
        """A cohort with a single class is rejected, not silently accepted."""
        labels = {f"OAS2_{i:04d}": 0 for i in range(1, 21)}
        with pytest.raises(ValueError, match="class"):
            split_subjects(labels, 0.3, 0.2, 0)


class TestDeterminism:
    """Validates independence from process state."""

    def test_same_seed_same_split(self) -> None:
        """Two calls with identical arguments agree."""
        assert split_subjects(_labels(30), 0.3, 0.2, 5) == split_subjects(
            _labels(30), 0.3, 0.2, 5
        )

    def test_different_seed_changes_split(self) -> None:
        """The seed actually drives the draw."""
        assert split_subjects(_labels(30), 0.3, 0.2, 1) != split_subjects(
            _labels(30), 0.3, 0.2, 2
        )

    def test_input_order_does_not_matter(self) -> None:
        """The same subjects in another dict order give the same split."""
        labels = _labels(30)
        shuffled = dict(random.Random(0).sample(sorted(labels.items()), len(labels)))
        assert split_subjects(labels, 0.3, 0.2, 5) == split_subjects(
            shuffled, 0.3, 0.2, 5
        )

    def test_global_rng_is_untouched(self) -> None:
        """The split neither reads nor reseeds the global NumPy or random RNG."""
        np.random.seed(123)
        random.seed(123)
        expected_numpy = np.random.rand()
        expected_python = random.random()
        np.random.seed(123)
        random.seed(123)

        split_subjects(_labels(30), 0.3, 0.2, 5)

        assert np.random.rand() == expected_numpy
        assert random.random() == expected_python


class TestOverrides:
    """Validates that manual overrides are applied before the ratios."""

    def test_manual_train_ids_stay_in_train_never_in_val(self) -> None:
        """Forced-train subjects are never drawn into val or test."""
        forced = ["OAS2_0001", "OAS2_0002", "OAS2_0003"]
        for seed in range(20):
            split = split_subjects(_labels(40), 0.3, 0.2, seed, manual_train=forced)
            assert set(forced) <= set(split.train)

    def test_manual_test_ids_stay_in_test(self) -> None:
        """Forced-test subjects end up in test."""
        forced = ["OAS2_0004", "OAS2_0005"]
        split = split_subjects(_labels(40), 0.3, 0.2, 1, manual_test=forced)
        assert set(forced) <= set(split.test)
        assert len(split.test) == 12

    def test_manual_test_larger_than_target_keeps_all_of_it(self) -> None:
        """An override above the test target is kept whole and nothing else drawn."""
        forced = [f"OAS2_{i:04d}" for i in range(1, 9)]
        split = split_subjects(_labels(20), 0.2, 0.2, 0, manual_test=forced)
        assert set(split.test) == set(forced)

    def test_overlapping_overrides_raise(self) -> None:
        """An ID in both override lists is rejected."""
        with pytest.raises(ValueError, match="OAS2_0001"):
            split_subjects(
                _labels(20),
                0.3,
                0.2,
                0,
                manual_train=["OAS2_0001"],
                manual_test=["OAS2_0001"],
            )


class TestFolds:
    """Validates the fixed test cohort and the cross-validation folds."""

    @pytest.mark.parametrize(
        ("n_subjects", "n_folds", "seed"),
        list(itertools.product([40, 57, 136], [3, 5], [0, 42])),
    )
    def test_every_eligible_subject_validates_exactly_once(
        self, n_subjects: int, n_folds: int, seed: int
    ) -> None:
        """The folds are disjoint, sit outside the test cohort, and together
        hold every non-test subject except the forced-train ones."""
        labels = _labels(n_subjects)
        scheme = split_folds(labels, n_folds, 0.3, seed, manual_train=FORCED_TRAIN)

        validated = [s for fold in scheme.folds for s in fold]
        assert len(validated) == len(set(validated))
        assert not set(validated) & set(scheme.test)
        assert set(validated) == set(labels) - set(scheme.test) - set(FORCED_TRAIN)
        assert len(scheme.folds) == n_folds

    def test_folds_are_balanced_in_size_and_class(self) -> None:
        """Fold sizes, and each class's count per fold, differ by at most one,
        so every validation cohort keeps the class balance of the whole set."""
        labels = _labels(136)
        scheme = split_folds(labels, 5, 0.3, 42, manual_train=FORCED_TRAIN)

        sizes = [len(fold) for fold in scheme.folds]
        assert max(sizes) - min(sizes) <= 1
        for cls in (0, 1):
            counts = [sum(labels[s] == cls for s in fold) for fold in scheme.folds]
            assert max(counts) - min(counts) <= 1
            assert min(counts) > 0

    def test_forced_train_subjects_train_in_every_fold(self) -> None:
        """Forced-train subjects never validate and are in every fold's
        training cohort; forced-test subjects stay in test."""
        scheme = split_folds(
            _labels(40),
            5,
            0.3,
            0,
            manual_train=FORCED_TRAIN,
            manual_test=["OAS2_0004"],
        )
        assert "OAS2_0004" in scheme.test
        for index in range(5):
            assert set(FORCED_TRAIN) <= set(scheme.fold(index).train)

    def test_fold_is_a_three_way_split_of_dev_and_test(self) -> None:
        """Fold i validates on fold i, trains on the rest of the non-test
        subjects, and tests on the shared test cohort."""
        scheme = split_folds(_labels(40), 5, 0.3, 0, manual_train=FORCED_TRAIN)
        for index in range(5):
            split = scheme.fold(index)
            assert split.val == scheme.folds[index]
            assert split.test == scheme.test
            assert set(split.train) == set(scheme.dev) - set(split.val)
            assert split.train == sorted(split.train)

    def test_test_cohort_is_the_three_way_split_s(self) -> None:
        """The test cohort is drawn first, exactly as the three-way split drew
        it, so results on test stay comparable with earlier runs. The pinned
        list is what that split drew for these subjects."""
        scheme = split_folds(_labels(40), 5, 0.3, 42, manual_train=FORCED_TRAIN)
        assert scheme.test == [
            "OAS2_0009",
            "OAS2_0012",
            "OAS2_0014",
            "OAS2_0019",
            "OAS2_0022",
            "OAS2_0023",
            "OAS2_0025",
            "OAS2_0030",
            "OAS2_0031",
            "OAS2_0032",
            "OAS2_0034",
            "OAS2_0035",
        ]
        three_way = split_subjects(_labels(40), 0.3, 0.2, 42, manual_train=FORCED_TRAIN)
        assert scheme.test == three_way.test

    def test_same_input_same_folds_whatever_the_order(self) -> None:
        """Identical arguments, in any dict order, give identical folds, and
        the seed drives the assignment."""
        labels = _labels(40)
        shuffled = dict(random.Random(0).sample(sorted(labels.items()), len(labels)))
        assert split_folds(labels, 5, 0.3, 5) == split_folds(shuffled, 5, 0.3, 5)
        assert split_folds(labels, 5, 0.3, 5) != split_folds(labels, 5, 0.3, 6)

    def test_fold_without_both_classes_raises(self) -> None:
        """Too few subjects of a class for the folds is refused."""
        labels = {**_labels(30), "OAS2_0099": 1}
        labels = {s: (1 if s in ("OAS2_0099", "OAS2_0001") else 0) for s in labels}
        with pytest.raises(ValueError, match="class"):
            split_folds(labels, 5, 0.3, 0)

    @pytest.mark.parametrize("n_folds", [0, 1])
    def test_fewer_than_two_folds_raise(self, n_folds: int) -> None:
        """Cross-validation needs at least two folds."""
        with pytest.raises(ValueError, match="fold"):
            split_folds(_labels(40), n_folds, 0.3, 0)
