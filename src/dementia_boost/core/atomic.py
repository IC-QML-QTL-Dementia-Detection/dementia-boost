"""Atomic file writes that are safe when several processes write at once.

A file is written to a temporary sibling and moved into place with
`os.replace`, so readers see either the old file or the complete new one,
never a partial file. The temporary name carries the process ID, so two
processes writing the same file (for example shards that start the same
configuration together) never share a temporary file.
"""

import os
from collections.abc import Iterator
from contextlib import contextmanager


@contextmanager
def atomic_path(path: str) -> Iterator[str]:
    """Yields a temporary path to write to, then moves it to `path`.

    The temporary file is moved into place only when the block finishes
    without an exception. If the block raises, the temporary file is removed
    and `path` is left as it was.

    Args:
        path: The final path of the file. Its directory must exist.

    Yields:
        A per-process temporary path next to `path`.

    Example:
        >>> with atomic_path("model.pt") as temp_path:  # doctest: +SKIP
        ...     torch.save(state, temp_path)
    """
    temp_path = f"{path}.{os.getpid()}.tmp"
    try:
        yield temp_path
        os.replace(temp_path, path)
    except BaseException:
        if os.path.exists(temp_path):
            os.remove(temp_path)
        raise
