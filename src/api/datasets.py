"""Opening the analytical data a request refers to.

A dataset reference (``AuditRunRequest``) is either a generated dataset (seed and size,
built in memory with only the detector tables) or the analytical database the server is
configured with (opened read-only). Read endpoints take the reference as query
parameters through ``dataset_query``.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Annotated

from fastapi import HTTPException, Query, status
from pydantic import ValidationError

from src.api.routes.audit import SIZE_SETTINGS
from src.api.schemas.audit import AuditRunRequest, DatasetSize, DatasetSource
from src.api.settings import ApiSettings
from src.generate.generator import GeneratorConfig, generate_dataset
from src.ingestion.validation import detector_tables_from
from src.storage.analytical_db import AnalyticalDatabase


@contextmanager
def open_dataset(reference: AuditRunRequest, settings: ApiSettings) -> Iterator[AnalyticalDatabase]:
    if reference.source is DatasetSource.GENERATED:
        if reference.seed is None:  # rejected by AuditRunRequest; kept as a safeguard
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "seed is required")
        dataset = generate_dataset(
            GeneratorConfig(seed=reference.seed, **SIZE_SETTINGS[reference.size])
        )
        tables = detector_tables_from(dataset.financial)
        del dataset  # ground truth is not used beyond this point
        with AnalyticalDatabase.in_memory() as database:
            database.load_tables(tables)
            yield database
        return
    if settings.financial_database is None:
        raise HTTPException(
            status.HTTP_409_CONFLICT, "no analytical database is configured for this server"
        )
    if not settings.financial_database.is_file():
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE,
            "the configured analytical database is not available",
        )
    with AnalyticalDatabase.open(settings.financial_database, read_only=True) as database:
        yield database


def dataset_query(
    source: Annotated[DatasetSource, Query(description="generated or database")],
    seed: Annotated[int | None, Query(ge=0, le=2**32 - 1)] = None,
    size: Annotated[DatasetSize, Query()] = DatasetSize.SMALL,
) -> AuditRunRequest:
    try:
        return AuditRunRequest(source=source, seed=seed, size=size)
    except ValidationError as error:
        messages = "; ".join(item["msg"] for item in error.errors())
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, messages) from error
