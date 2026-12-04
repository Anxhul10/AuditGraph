import { useId, useState, type FormEvent } from "react";

import type { AuditRunRequest, DatasetSize } from "../api/types";

const MAX_SEED = 2 ** 32 - 1;

export function AuditRunForm({
  disabled,
  onSubmit,
}: {
  disabled: boolean;
  onSubmit: (request: AuditRunRequest) => void;
}) {
  const seedId = useId();
  const sizeId = useId();
  const [seed, setSeed] = useState("");
  const [size, setSize] = useState<DatasetSize>("small");
  const [error, setError] = useState<string | null>(null);

  function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const trimmed = seed.trim();
    const parsed = Number(trimmed);
    if (!/^\d+$/.test(trimmed) || !Number.isSafeInteger(parsed) || parsed > MAX_SEED) {
      setError(`Enter a whole number between 0 and ${MAX_SEED}.`);
      return;
    }
    setError(null);
    onSubmit({ source: "generated", seed: parsed, size });
  }

  return (
    <form className="run-form" onSubmit={handleSubmit} noValidate>
      <div className="run-form__field">
        <label htmlFor={seedId}>Dataset seed</label>
        <input
          id={seedId}
          inputMode="numeric"
          value={seed}
          onChange={(event) => setSeed(event.target.value)}
          aria-invalid={error !== null}
          aria-describedby={error ? `${seedId}-error` : undefined}
          placeholder="e.g. 7"
        />
      </div>
      <div className="run-form__field">
        <label htmlFor={sizeId}>Dataset size</label>
        <select
          id={sizeId}
          value={size}
          onChange={(event) => setSize(event.target.value as DatasetSize)}
        >
          <option value="small">Small</option>
          <option value="standard">Standard</option>
        </select>
      </div>
      <button type="submit" className="button" disabled={disabled}>
        {disabled ? "Running…" : "Run audit"}
      </button>
      {error ? (
        <p id={`${seedId}-error`} className="run-form__error" role="alert">
          {error}
        </p>
      ) : null}
    </form>
  );
}
