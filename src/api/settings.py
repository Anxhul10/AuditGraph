"""API configuration. Nothing is read from or written to a default location."""

import os
from dataclasses import dataclass
from pathlib import Path

from src.config import DEFAULT_RULES_PATH

FINANCIAL_DATABASE_ENV = "AUDITGRAPH_FINANCIAL_DATABASE"
RULES_PATH_ENV = "AUDITGRAPH_RULES_PATH"
APPLICATION_DATABASE_ENV = "AUDITGRAPH_APPLICATION_DATABASE"


@dataclass(frozen=True)
class ApiSettings:
    """Optional paths; nothing is assumed.

    * ``financial_database``: without it only generated datasets can be audited.
    * ``application_database``: SQLite file for cases; without it case endpoints are off.
    """

    financial_database: Path | None = None
    rules_path: Path = DEFAULT_RULES_PATH
    application_database: Path | None = None

    @classmethod
    def from_environment(cls) -> "ApiSettings":
        database = os.environ.get(FINANCIAL_DATABASE_ENV)
        rules = os.environ.get(RULES_PATH_ENV)
        application = os.environ.get(APPLICATION_DATABASE_ENV)
        return cls(
            financial_database=Path(database) if database else None,
            rules_path=Path(rules) if rules else DEFAULT_RULES_PATH,
            application_database=Path(application) if application else None,
        )
