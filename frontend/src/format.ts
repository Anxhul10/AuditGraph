import type { Evidence, TypedValue } from "./api/types";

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
