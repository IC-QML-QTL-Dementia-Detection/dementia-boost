"""Where the artifacts of a run live on disk.

`ResultsLayout` is the only code that knows the directory scheme

    <root>/<kind>/<paradigm>/<config_id>/fold_<i>/seed_<n>.<ext>

with the kinds `checkpoints`, `histories`, `metrics`, and `plots`, and one
`config.json` per configuration next to its fold directories. Every path is
derived from the run specification (or its IDs), so nothing recovers
configuration from a file name. All runs of one configuration, on every fold
and seed, share its directory.
"""

import glob
import json
import os

from dementia_boost.core.atomic import atomic_path
from dementia_boost.core.identity import (
    Paradigm,
    RunSpec,
    config_id,
    configuration_fields,
    label,
)

DEFAULT_RESULTS_ROOT = "./data/results"
RESULT_COHORTS = ("val", "test")
CONFIG_NAME = "config.json"
HISTORY_GLOB = os.path.join("fold_*", "seed_*.json")


def config_payload(spec: RunSpec) -> dict:
    """Builds the description of a spec's configuration.

    This is the content of `config.json`, and it is also stored in the results
    files, so metrics always say which configuration they were computed for.

    Args:
        spec: The run specification.

    Returns:
        A dictionary with the `config_id`, the label without fold and seed, and
        the spec without its run-only fields (seed, fold, backbone).
    """
    return {
        "config_id": config_id(spec),
        "label": label(spec, include_seed=False),
        "spec": configuration_fields(spec),
    }


def _set_fields(spec_data: dict) -> dict:
    """Drops the `None` fields of a serialised spec.

    `None` fields are not part of a spec's identity (`short_hash` drops them),
    so a `config.json` written before an optional field existed describes the
    same configuration as one that lists the field as `None`.

    Args:
        spec_data: A serialised spec.

    Returns:
        The fields whose value is not `None`.
    """
    return {key: value for key, value in spec_data.items() if value is not None}


class ConfigCollisionError(ValueError):
    """Raised when two different specs map to the same configuration ID."""


class ResultsLayout:
    """Builds and checks the artifact paths of runs.

    Attributes:
        root: Base directory holding the artifact trees.
    """

    def __init__(self, root: str = DEFAULT_RESULTS_ROOT) -> None:
        """Initializes the layout.

        Args:
            root: Base directory of the artifact trees. Defaults to
                "./data/results".
        """
        self.root = root

    def checkpoint_path(self, spec: RunSpec) -> str:
        """Returns the checkpoint file of a run.

        Args:
            spec: The run specification.

        Returns:
            `<root>/checkpoints/<paradigm>/<config_id>/fold_<i>/seed_<n>.pt`.
        """
        return self._run_path("checkpoints", spec, "pt")

    def history_path(self, spec: RunSpec) -> str:
        """Returns the training history file of a run.

        Args:
            spec: The run specification.

        Returns:
            `<root>/histories/<paradigm>/<config_id>/fold_<i>/seed_<n>.json`.
        """
        return self._run_path("histories", spec, "json")

    def config_path(self, spec: RunSpec) -> str:
        """Returns the `config.json` of a run's configuration.

        Args:
            spec: The run specification.

        Returns:
            `<root>/histories/<paradigm>/<config_id>/config.json`.
        """
        return os.path.join(
            self._config_dir("histories", spec.paradigm, config_id(spec)), CONFIG_NAME
        )

    def history_dir(self, paradigm: Paradigm | str, configuration: str) -> str:
        """Returns the directory holding the histories of one configuration.

        Args:
            paradigm: The paradigm.
            configuration: The `config_id`.

        Returns:
            `<root>/histories/<paradigm>/<config_id>`.
        """
        return self._config_dir("histories", paradigm, configuration)

    def history_files(
        self, paradigm: Paradigm | str | None = None, configuration: str | None = None
    ) -> list[str]:
        """Lists the training history files on disk.

        Only the directory scheme is used to find the files; what a history is
        comes from its content, not its name.

        Args:
            paradigm: Restrict to one paradigm. Defaults to all.
            configuration: Restrict to one `config_id`. Defaults to all.

        Returns:
            The sorted paths of the `fold_*/seed_*.json` files, without
            `config.json` and without temporary files.
        """
        pattern = os.path.join(
            glob.escape(self.root),
            "histories",
            Paradigm(paradigm).value if paradigm is not None else "*",
            configuration if configuration is not None else "*",
            HISTORY_GLOB,
        )
        return sorted(glob.glob(pattern))

    def metrics_path(
        self, paradigm: Paradigm | str, configuration: str, cohort: str
    ) -> str:
        """Returns the results file of one configuration on one cohort.

        Args:
            paradigm: The paradigm.
            configuration: The `config_id`.
            cohort: "val" or "test".

        Returns:
            `<root>/metrics/<paradigm>/<config_id>/<cohort>_results.json`.

        Raises:
            ValueError: If `cohort` is not "val" or "test".
        """
        if cohort not in RESULT_COHORTS:
            raise ValueError(
                f"Unknown cohort {cohort!r} for results; expected one of "
                f"{RESULT_COHORTS}."
            )
        return os.path.join(
            self._config_dir("metrics", paradigm, configuration),
            f"{cohort}_results.json",
        )

    def configs_with_metrics(self, paradigm: Paradigm | str, cohort: str) -> list[str]:
        """Lists the configurations that have a results file for a cohort.

        Args:
            paradigm: The paradigm.
            cohort: "val" or "test".

        Returns:
            The sorted `config_id`s whose results file exists.
        """
        pattern = os.path.join(
            glob.escape(self.root),
            "metrics",
            Paradigm(paradigm).value,
            "*",
            f"{cohort}_results.json",
        )
        return sorted(os.path.basename(os.path.dirname(p)) for p in glob.glob(pattern))

    def report_path(self) -> str:
        """Returns the file the comparative report is written to.

        Returns:
            `<root>/metrics/comparative_report.json`.
        """
        return os.path.join(self.root, "metrics", "comparative_report.json")

    def study_manifest_path(self, name: str) -> str:
        """Returns the manifest file of a parameter study.

        Args:
            name: The study name.

        Returns:
            `<root>/studies/<name>.json`.
        """
        return os.path.join(self.root, "studies", f"{name}.json")

    def plots_dir(self, paradigm: Paradigm | str, configuration: str) -> str:
        """Returns the plot directory of one configuration.

        Args:
            paradigm: The paradigm.
            configuration: The `config_id`.

        Returns:
            `<root>/plots/<paradigm>/<config_id>`.
        """
        return self._config_dir("plots", paradigm, configuration)

    def is_done(self, spec: RunSpec) -> bool:
        """Tells whether a run's checkpoint already exists.

        Args:
            spec: The run specification.

        Returns:
            True if the checkpoint of exactly this spec is on disk. A spec that
            differs in any field has another directory, so it is never mistaken
            for a finished run.
        """
        return os.path.exists(self.checkpoint_path(spec))

    def write_config(self, spec: RunSpec) -> None:
        """Writes the `config.json` of a run's configuration, atomically.

        The file holds the configuration ID, its label, and the spec without
        its run-only fields. Writing it again for another fold or seed of the
        same configuration leaves it unchanged.

        Args:
            spec: The run specification.

        Raises:
            ConfigCollisionError: If a `config.json` already exists under this
                ID with a different spec (`None` fields are ignored).
        """
        path = self.config_path(spec)
        payload = config_payload(spec)

        if os.path.exists(path):
            with open(path) as handle:
                existing = json.load(handle)
            if _set_fields(existing["spec"]) != _set_fields(payload["spec"]):
                raise ConfigCollisionError(
                    f"Configuration ID {payload['config_id']!r} already belongs to "
                    f"a different spec: {existing['spec']} versus {payload['spec']}."
                )
            return

        os.makedirs(os.path.dirname(path), exist_ok=True)
        with atomic_path(path) as temp_path, open(temp_path, "w") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")

    def _config_dir(
        self, kind: str, paradigm: Paradigm | str, configuration: str
    ) -> str:
        """Joins the root, artifact kind, paradigm, and configuration ID."""
        return os.path.join(self.root, kind, Paradigm(paradigm).value, configuration)

    def _run_path(self, kind: str, spec: RunSpec, extension: str) -> str:
        """Builds `<root>/<kind>/<paradigm>/<config_id>/fold_<i>/seed_<n>.<ext>`.

        Args:
            kind: The artifact kind.
            spec: The run specification.
            extension: The file extension, without the dot.

        Returns:
            The path of the run's file.
        """
        return os.path.join(
            self._config_dir(kind, spec.paradigm, config_id(spec)),
            f"fold_{spec.fold}",
            f"seed_{spec.seed}.{extension}",
        )
