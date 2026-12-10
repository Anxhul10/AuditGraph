import { useId, useState, type FormEvent } from "react";

import type { AuditRunRequest, DatasetSize, DatasetSource } from "../api/types";

const MAX_SEED = 2 ** 32 - 1;

/** Chooses the dataset every page works on: a generated seed or the configured database. */
export function DatasetPicker({
  value,
  busy,
  onApply,
}: {
  value: AuditRunRequest | null;
  busy: boolean;
  onApply: (dataset: AuditRunRequest) => void;
}) {
  const id = useId();
  const [source, setSource] = useState<DatasetSource>(value?.source ?? "generated");
  const [seed, setSeed] = useState(value?.source === "generated" ? String(value.seed) : "");
  const [size, setSize] = useState<DatasetSize>(
    value?.source === "generated" ? (value.size ?? "small") : "small",
  );
  const [error, setError] = useState<string | null>(null);

  function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (source === "database") {
      setError(null);
      onApply({ source: "database" });
      return;
    }
    const trimmed = seed.trim();
    const parsed = Number(trimmed);
    if (!/^\d+$/.test(trimmed) || !Number.isSafeInteger(parsed) || parsed > MAX_SEED) {
      setError(`Enter a whole-number seed between 0 and ${MAX_SEED}.`);
      return;
    }
    setError(null);
    onApply({ source: "generated", seed: parsed, size });
  }

  return (
    <form className="dataset-picker" onSubmit={submit} noValidate aria-label="Dataset">
      <label className="field" htmlFor={`${id}-source`}>
        Dataset
        <select
          id={`${id}-source`}
          value={source}
          onChange={(event) => setSource(event.target.value as DatasetSource)}
        >
          <option value="generated">Generated (seed)</option>
          <option value="database">Configured database</option>
        </select>
      </label>
      {source === "generated" ? (
        <>
          <label className="field" htmlFor={`${id}-seed`}>
            Seed
            <input
              id={`${id}-seed`}
              inputMode="numeric"
              value={seed}
              onChange={(event) => setSeed(event.target.value)}
              aria-invalid={error !== null}
              aria-describedby={error ? `${id}-error` : undefined}
              placeholder="e.g. 7"
            />
          </label>
          <label className="field" htmlFor={`${id}-size`}>
            Size
            <select
              id={`${id}-size`}
              value={size}
              onChange={(event) => setSize(event.target.value as DatasetSize)}
            >
              <option value="small">Small</option>
              <option value="standard">Standard</option>
            </select>
          </label>
        </>
      ) : null}
      <button type="submit" className="button" disabled={busy}>
        {busy ? "Running audit…" : "Run audit"}
      </button>
      {error ? (
        <p id={`${id}-error`} className="field__error" role="alert">
          {error}
        </p>
      ) : null}
    </form>
  );
}
