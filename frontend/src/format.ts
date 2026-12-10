import type { Evidence, ReviewStatus, TypedValue } from "./api/types";

/** Display text for a typed value. Decimals arrive as exact strings and are shown unchanged. */
export function formatValue({ value, kind }: TypedValue): string {
  if (value === null || kind === "null") {
    return "—";
  }
  if (kind === "boolean") {
    return value ? "yes" : "no";
  }
  if (kind === "float" && typeof value === "number") {
    return value.toLocaleString(undefined, { maximumFractionDigits: 4 });
  }
  return String(value);
}

/** "invoices/INV000123": where a piece of evidence is stored. */
export function evidenceReference(evidence: Evidence): string {
  return `${evidence.source_table}/${evidence.source_record_id}`;
}

/** "split_payments" -> "Split payments". */
export function humanize(identifier: string): string {
  const text = identifier.replace(/_/g, " ");
  return text.charAt(0).toUpperCase() + text.slice(1);
}

/** A timestamp in the reader's locale, with the UTC value kept in the title attribute. */
export function formatDateTime(iso: string): string {
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) {
    return iso;
  }
  return date.toLocaleString(undefined, {
    year: "numeric",
    month: "short",
    day: "2-digit",
    hour: "2-digit",
    minute: "2-digit",
  });
}

/** A cell value from a backend record (amounts arrive as exact strings). */
export function formatCell(value: unknown): string {
  if (value === null || value === undefined) return "—";
  if (typeof value === "boolean") return value ? "yes" : "no";
  return String(value);
}

export const REVIEW_STATUS_LABELS: Record<ReviewStatus, string> = {
  open: "Open",
  under_review: "Under review",
  confirmed_concern: "Confirmed concern",
  false_positive: "False positive",
  closed: "Closed",
};

/**
 * Review moves the backend accepts (src/storage/application_db.py ALLOWED_TRANSITIONS).
 * Mirrored here only to offer sensible choices; the server enforces them.
 */
export const ALLOWED_REVIEW_MOVES: Record<ReviewStatus, [ReviewStatus, ...ReviewStatus[]]> = {
  open: ["under_review"],
  under_review: ["open", "confirmed_concern", "false_positive"],
  confirmed_concern: ["under_review", "closed"],
  false_positive: ["under_review", "closed"],
  closed: ["under_review"],
};
