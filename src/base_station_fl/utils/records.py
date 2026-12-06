"""Write schema-checked CSV records for a new run."""

import csv
from collections.abc import Iterable, Mapping
from pathlib import Path
from types import TracebackType
from typing import IO, Any


class CsvRecordWriter:
    """Use a separate instance for each per-round or per-client table."""

    def __init__(self, path: str | Path, fields: Iterable[str]) -> None:
        self.path = Path(path)
        self.fields = tuple(fields)
        if not self.fields or any(not field for field in self.fields):
            raise ValueError("CSV fields must be nonempty")
        self._field_names = frozenset(self.fields)
        if len(self._field_names) != len(self.fields):
            raise ValueError("CSV fields must be unique")
        self._stream: IO[str] | None = None
        self._writer: csv.DictWriter[str] | None = None

    def __enter__(self) -> "CsvRecordWriter":
        # Exclusive creation protects existing experiment results from a rerun.
        stream = self.path.open("x", encoding="utf-8", newline="")
        try:
            writer = csv.DictWriter(stream, fieldnames=self.fields)
            writer.writeheader()
            stream.flush()
        except BaseException:
            stream.close()
            raise
        self._stream = stream
        self._writer = writer
        return self

    def write(self, row: Mapping[str, Any]) -> None:
        """Require the declared fields before appending and flushing a row."""
        if self._writer is None or self._stream is None:
            raise RuntimeError("Open CsvRecordWriter with a with statement")
        missing = self._field_names - row.keys()
        extra = row.keys() - self._field_names
        if missing or extra:
            raise ValueError(f"CSV schema mismatch: missing={sorted(missing)}, extra={sorted(extra)}")
        self._writer.writerow(dict(row))
        self._stream.flush()

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        if self._stream is not None:
            self._stream.close()
        self._writer = None
        self._stream = None
