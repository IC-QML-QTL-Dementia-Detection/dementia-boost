"""Unit tests for the deterministic split into a test cohort and folds.

Regression coverage
-------------------
- The split read and reseeded the global NumPy RNG.
- Nothing checked that the cohorts were disjoint or contained both classes.
- The split depended on the per-process string hash seed (checked across
  processes in `test_split_leak.py`).
"""

import itertools
import random

import numpy as np
import pytest

from dementia_boost.data.split import split_folds

FORCED_TRAIN = ["OAS2_0001", "OAS2_0002"]


def _labels(n: int) -> dict[str, int]:
    """Builds n subjects with alternating labels."""
    return {f"OAS2_{i:04d}": i % 2 for i in range(1, n + 1)}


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

    def test_fold_is_a_three_way_split_of_dev_and_test(self) -> None:
        """Fold i validates on fold i, trains on the rest of the non-test
        subjects, and tests on the shared test cohort, each sorted."""
        scheme = split_folds(_labels(40), 5, 0.3, 0, manual_train=FORCED_TRAIN)
        for index in range(5):
            split = scheme.fold(index)
            assert split.val == scheme.folds[index]
            assert split.test == scheme.test
            assert set(split.train) == set(scheme.dev) - set(split.val)
            assert split.train == sorted(split.train)

    def test_test_size_follows_the_ratio(self) -> None:
        """Test is 30% of each class, so 30 of 100 subjects."""
        assert len(split_folds(_labels(100), 5, 0.3, 0).test) == 30

    def test_test_cohort_is_pinned(self) -> None:
        """The test cohort is drawn first, exactly as the earlier three-way
        split drew it, so results on test stay comparable with earlier runs.
        The pinned list is what that split drew for these subjects."""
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

    def test_fold_without_both_classes_raises(self) -> None:
        """Too few subjects of a class for the folds is refused."""
        labels = {s: (1 if s in ("OAS2_0099", "OAS2_0001") else 0) for s in _labels(30)}
        labels["OAS2_0099"] = 1
        with pytest.raises(ValueError, match="class"):
            split_folds(labels, 5, 0.3, 0)

    @pytest.mark.parametrize("n_folds", [0, 1])
    def test_fewer_than_two_folds_raise(self, n_folds: int) -> None:
        """Cross-validation needs at least two folds."""
        with pytest.raises(ValueError, match="fold"):
            split_folds(_labels(40), n_folds, 0.3, 0)


class TestDeterminism:
    """Validates independence from process state."""

    def test_same_input_same_folds_whatever_the_order(self) -> None:
        """Identical arguments, in any dict order, give identical folds, and
        the seed drives the assignment."""
        labels = _labels(40)
        shuffled = dict(random.Random(0).sample(sorted(labels.items()), len(labels)))
        assert split_folds(labels, 5, 0.3, 5) == split_folds(shuffled, 5, 0.3, 5)
        assert split_folds(labels, 5, 0.3, 5) != split_folds(labels, 5, 0.3, 6)

    def test_global_rng_is_untouched(self) -> None:
        """The split neither reads nor reseeds the global NumPy or random RNG."""
        np.random.seed(123)
        random.seed(123)
        expected_numpy = np.random.rand()
        expected_python = random.random()
        np.random.seed(123)
        random.seed(123)

        split_folds(_labels(40), 5, 0.3, 5)

        assert np.random.rand() == expected_numpy
        assert random.random() == expected_python


class TestOverrides:
    """Validates that manual overrides are applied before the draws."""

    def test_forced_train_subjects_train_in_every_fold(self) -> None:
        """Forced-train subjects never validate or test, whatever the seed,
        and are in every fold's training cohort."""
        for seed in range(20):
            scheme = split_folds(_labels(40), 5, 0.3, seed, manual_train=FORCED_TRAIN)
            assert scheme.train_only == FORCED_TRAIN
            for index in range(5):
                assert set(FORCED_TRAIN) <= set(scheme.fold(index).train)

    def test_manual_test_ids_stay_in_test(self) -> None:
        """Forced-test subjects end up in test, counted in its size."""
        forced = ["OAS2_0004", "OAS2_0005"]
        scheme = split_folds(_labels(40), 5, 0.3, 1, manual_test=forced)
        assert set(forced) <= set(scheme.test)
        assert len(scheme.test) == 12

    def test_manual_test_larger_than_target_keeps_all_of_it(self) -> None:
        """An override above the test target is kept whole and nothing else drawn."""
        forced = [f"OAS2_{i:04d}" for i in range(1, 9)]
        scheme = split_folds(_labels(30), 2, 0.2, 0, manual_test=forced)
        assert scheme.test == sorted(forced)

    def test_overlapping_overrides_raise(self) -> None:
        """An ID in both override lists is rejected."""
        with pytest.raises(ValueError, match="OAS2_0001"):
            split_folds(
                _labels(20),
                2,
                0.3,
                0,
                manual_train=["OAS2_0001"],
                manual_test=["OAS2_0001"],
            )
