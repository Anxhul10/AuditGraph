"""API configuration. Nothing is read from or written to a default location."""

import os
from dataclasses import dataclass
from pathlib import Path

from src.config import DEFAULT_RULES_PATH

FINANCIAL_DATABASE_ENV = "AUDITGRAPH_FINANCIAL_DATABASE"
RULES_PATH_ENV = "AUDITGRAPH_RULES_PATH"
APPLICATION_DATABASE_ENV = "AUDITGRAPH_APPLICATION_DATABASE"
ALLOWED_HOSTS_ENV = "AUDITGRAPH_ALLOWED_HOSTS"
DEFAULT_ALLOWED_HOSTS: tuple[str, ...] = ("localhost", "127.0.0.1")


@dataclass(frozen=True)
class ApiSettings:
    """Optional paths; nothing is assumed.

    * ``financial_database``: without it only generated datasets can be audited.
    * ``application_database``: SQLite file for cases; without it case endpoints are off.
    """

    financial_database: Path | None = None
    rules_path: Path = DEFAULT_RULES_PATH
    application_database: Path | None = None
    # Host names the API answers to (see src.api.security). Add a LAN name or address
    # only if the API must be reached from another machine.
    allowed_hosts: tuple[str, ...] = DEFAULT_ALLOWED_HOSTS

    @classmethod
    def from_environment(cls) -> "ApiSettings":
        database = os.environ.get(FINANCIAL_DATABASE_ENV)
        rules = os.environ.get(RULES_PATH_ENV)
        application = os.environ.get(APPLICATION_DATABASE_ENV)
        hosts = tuple(
            host.strip()
            for host in os.environ.get(ALLOWED_HOSTS_ENV, "").split(",")
            if host.strip()
        )
        return cls(
            financial_database=Path(database) if database else None,
            rules_path=Path(rules) if rules else DEFAULT_RULES_PATH,
            application_database=Path(application) if application else None,
            allowed_hosts=hosts or DEFAULT_ALLOWED_HOSTS,
        )
