"""Masking of vendor bank-account and tax-ID values in data shown outside the engine.

``IdentifierMask`` replaces each identifier with a stable reference such as
``bank_account#1a2b3c4d5e6f``: a SHA-256 digest of the dataset ID, identifier type and
normalized value. Equal identifiers get equal references, so sharing stays visible, but
the value itself is not shown. Every original spelling seen in the vendor table and its
normalized form are replaced, in structured fields and in free text alike.
"""

import hashlib
import re
from collections.abc import Iterable, Mapping
from typing import Any

from src.graph.matching import IdentifierType, normalize_identifier


class IdentifierMask:
    """Replaces bank-account and tax-ID values with stable, non-reversible references."""

    def __init__(self, dataset_id: str, vendors: Iterable[Mapping[str, Any]]) -> None:
        self._dataset_id = dataset_id
        replacements: dict[str, str] = {}
        for vendor in vendors:
            for identifier_type in IdentifierType:
                raw = vendor[identifier_type.value]
                normalized = normalize_identifier(raw)
                if normalized is None:
                    continue
                reference = self.reference(identifier_type, normalized)
                replacements[normalized] = reference
                replacements[str(raw).strip()] = reference
        self._replacements = replacements
        self._pattern = (
            re.compile(
                "|".join(re.escape(value) for value in sorted(replacements, key=len, reverse=True))
            )
            if replacements
            else None
        )

    def reference(self, identifier_type: IdentifierType, normalized: str) -> str:
        payload = f"{self._dataset_id}|{identifier_type.value}|{normalized}".encode()
        return f"{identifier_type.value}#{hashlib.sha256(payload).hexdigest()[:12]}"

    def masked(self, identifier_type: IdentifierType, raw: object) -> dict[str, str] | None:
        normalized = normalize_identifier(raw)
        if normalized is None:
            return None
        return {"ref": self.reference(identifier_type, normalized), "last4": normalized[-4:]}

    def redact(self, text: str) -> str:
        if self._pattern is None:
            return text
        return self._pattern.sub(lambda match: self._replacements[match.group(0)], text)
