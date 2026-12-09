"""Deterministic patient-level splits: three cohorts, or a test cohort and folds.

`split_subjects` gives one train, validation, and test split; `split_folds`
gives a fixed test cohort and k cross-validation folds of the other subjects,
with the same test cohort for the same arguments. Both are pure functions of
their arguments. They sort the subject IDs before drawing, use their own random
generator, and never touch global RNG state, so the same input and seed give
the same assignment in every process and on every machine.
"""

import random
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

COHORT_NAMES = ("train", "val", "test")


@dataclass(frozen=True)
class SubjectSplit:
    """Subject IDs of the three cohorts, each sorted.

    Attributes:
        train: Subjects used to fit models.
        val: Subjects used for monitoring and selection.
        test: Subjects reported on once, never used to choose anything.
    """

    train: list[str]
    val: list[str]
    test: list[str]


def split_subjects(
    labels: Mapping[str, int],
    test_ratio: float = 0.3,
    val_ratio: float = 0.2,
    seed: int = 42,
    manual_train: Iterable[str] = (),
    manual_test: Iterable[str] = (),
) -> SubjectSplit:
    """Splits subjects into train, validation, and test cohorts.

    Order of operations: manual overrides are fixed first, then the test cohort
    is drawn from the remaining subjects, then the validation cohort is drawn
    from the subjects that are neither test nor forced into train. Everything
    left is train.

    Both draws are stratified by class, so every cohort keeps the class balance
    of the whole set. Per class, the test size is `round(n_class * test_ratio)`
    counting forced test subjects; if the manual test list is already larger,
    it is kept whole and nothing more is drawn. The validation size is
    `round(n_class_non_test * val_ratio)`, capped at the subjects eligible for
    it (forced-train subjects are not).

    Args:
        labels: Mapping of canonical subject ID to binary label.
        test_ratio: Share of all subjects placed in the test cohort.
        val_ratio: Share of the non-test subjects placed in the validation
            cohort.
        seed: Seed of the local generator used for both draws.
        manual_train: Subject IDs forced into train. They never enter val.
        manual_test: Subject IDs forced into test.

    Returns:
        The three sorted cohorts.

    Raises:
        ValueError: If an ID is in both override lists, or if a cohort ends up
            with fewer than two classes.
    """
    forced_train = set(manual_train)
    rng = random.Random(seed)
    test = _draw_test(labels, test_ratio, rng, forced_train, set(manual_test))

    non_test = [s for s in sorted(labels) if s not in test]
    val: set[str] = set()
    for cls in sorted(set(labels.values())):
        members = [s for s in non_test if labels[s] == cls]
        pool = [s for s in members if s not in forced_train]
        val |= _draw(pool, round(len(members) * val_ratio), rng)

    train = set(non_test) - val

    split = SubjectSplit(sorted(train), sorted(val), sorted(test))
    _require_both_classes(split, labels)
    return split


@dataclass(frozen=True)
class FoldSplit:
    """A fixed test cohort and k validation folds of the other subjects.

    Fold i is the three-way split that validates on `folds[i]`, trains on every
    other non-test subject, and tests on `test` (`fold(i)`). Each non-test
    subject validates in exactly one fold, except the forced-train subjects,
    which are in the training cohort of every fold.

    Attributes:
        test: Subjects reported on, never used to train or choose; shared by
            every fold. Sorted.
        folds: Validation subjects of each fold, each list sorted.
        train_only: Forced-train subjects, in no validation fold. Sorted.
    """

    test: list[str]
    folds: list[list[str]]
    train_only: list[str]

    @property
    def dev(self) -> list[str]:
        """Every non-test subject, sorted: the folds and the forced-train ones."""
        return sorted([*self.train_only, *(s for fold in self.folds for s in fold)])

    def fold(self, index: int) -> SubjectSplit:
        """Returns the three-way split of one fold.

        Args:
            index: The fold, from 0 to `len(folds) - 1`.

        Returns:
            Train (every non-test subject outside the fold), validation (the
            fold), and the shared test cohort, each sorted.

        Raises:
            IndexError: If the fold does not exist.
        """
        val = self.folds[index]
        train = [s for s in self.dev if s not in set(val)]
        return SubjectSplit(train=train, val=list(val), test=list(self.test))


def split_folds(
    labels: Mapping[str, int],
    n_folds: int = 5,
    test_ratio: float = 0.3,
    seed: int = 42,
    manual_train: Iterable[str] = (),
    manual_test: Iterable[str] = (),
) -> FoldSplit:
    """Splits subjects into a fixed test cohort and k cross-validation folds.

    The test cohort is drawn first, by the same code and generator state as in
    `split_subjects`, so the same arguments give the same test cohort as the
    three-way split. The remaining subjects that are not forced into train are
    then dealt into the folds, class by class: each class is shuffled with the
    same generator and dealt round-robin, the deal continuing across classes,
    so fold sizes and each class's count per fold differ by at most one.

    Args:
        labels: Mapping of canonical subject ID to binary label.
        n_folds: Number of folds, at least 2.
        test_ratio: Share of all subjects placed in the test cohort.
        seed: Seed of the local generator used for both draws.
        manual_train: Subject IDs forced into training. They are in the
            training cohort of every fold and validate in none.
        manual_test: Subject IDs forced into test.

    Returns:
        The test cohort, the folds, and the forced-train subjects.

    Raises:
        ValueError: If there are fewer than two folds, an ID is in both
            override lists, or the test cohort or a fold lacks a class.
    """
    if n_folds < 2:
        raise ValueError(f"Cross-validation needs at least 2 folds, got {n_folds}.")
    forced_train = set(manual_train)
    rng = random.Random(seed)
    test = _draw_test(labels, test_ratio, rng, forced_train, set(manual_test))

    folds: list[list[str]] = [[] for _ in range(n_folds)]
    position = 0
    for cls in sorted(set(labels.values())):
        pool = [
            s
            for s in sorted(labels)
            if labels[s] == cls and s not in test and s not in forced_train
        ]
        rng.shuffle(pool)
        for subject in pool:
            folds[position % n_folds].append(subject)
            position += 1

    scheme = FoldSplit(
        test=sorted(test),
        folds=[sorted(fold) for fold in folds],
        train_only=sorted(s for s in forced_train if s in labels),
    )
    for index in range(n_folds):
        _require_both_classes(scheme.fold(index), labels, f"fold {index}: ")
    return scheme


def _draw_test(
    labels: Mapping[str, int],
    test_ratio: float,
    rng: random.Random,
    forced_train: set[str],
    forced_test: set[str],
) -> set[str]:
    """Draws the test cohort, stratified by class, after the overrides.

    Per class, the test size is `round(n_class * test_ratio)` counting forced
    test subjects; if the manual test list is already larger, it is kept
    whole and nothing more is drawn. Forced-train subjects are never drawn.

    Args:
        labels: Mapping of canonical subject ID to binary label.
        test_ratio: Share of all subjects placed in the test cohort.
        rng: The generator that owns the draw; it advances by the draw.
        forced_train: Subject IDs forced into training.
        forced_test: Subject IDs forced into test.

    Returns:
        The test subjects.

    Raises:
        ValueError: If an ID is in both override lists.
    """
    both = forced_train & forced_test
    if both:
        raise ValueError(f"IDs forced into both train and test: {sorted(both)}")

    subjects = sorted(labels)
    test = set(forced_test)
    for cls in sorted(set(labels.values())):
        members = [s for s in subjects if labels[s] == cls]
        pool = [s for s in members if s not in forced_train | forced_test]
        target = round(len(members) * test_ratio)
        already = len([s for s in members if s in forced_test])
        test |= _draw(pool, target - already, rng)
    return test


def _draw(pool: list[str], count: int, rng: random.Random) -> set[str]:
    """Draws up to `count` subjects from a sorted pool with the given generator.

    Args:
        pool: Eligible subject IDs, sorted.
        count: Number to draw. Zero or less draws nothing; more than the pool
            holds draws the whole pool.
        rng: The generator that owns the draw.

    Returns:
        The drawn subject IDs.
    """
    shuffled = list(pool)
    rng.shuffle(shuffled)
    return set(shuffled[: max(0, count)])


def _require_both_classes(
    split: SubjectSplit, labels: Mapping[str, int], where: str = ""
) -> None:
    """Raises if any cohort of the split lacks one of the two classes.

    Args:
        split: The split to check.
        labels: Mapping of canonical subject ID to binary label.
        where: Prefix of the error message, naming the fold if any.

    Raises:
        ValueError: If a cohort is empty or holds a single class.
    """
    for name, cohort in (
        ("train", split.train),
        ("val", split.val),
        ("test", split.test),
    ):
        if len({labels[subject] for subject in cohort}) < 2:
            raise ValueError(
                f"{where}The {name} cohort does not contain both classes "
                f"({len(cohort)} subjects). Change the seed or the ratios."
            )
