"""Dataset context shared by audit rules."""

from src.storage.analytical_db import AnalyticalDatabase


class DatasetContextError(ValueError):
    """Raised when the analytical database does not describe exactly one dataset."""


def current_dataset_id(database: AnalyticalDatabase) -> str:
    """The ``dataset_id`` of the single dataset loaded in ``database``.

    Raises:
        DatasetContextError: if ``dataset_metadata`` does not hold exactly one row.
    """
    rows = database.fetch_records("SELECT dataset_id FROM dataset_metadata")
    if len(rows) != 1:
        raise DatasetContextError(
            f"dataset_metadata must hold exactly one dataset, found {len(rows)} rows"
        )
    return str(rows[0]["dataset_id"])
