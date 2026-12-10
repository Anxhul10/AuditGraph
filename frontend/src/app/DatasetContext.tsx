import { createContext, useCallback, useContext, useEffect, useMemo, useState, type ReactNode } from "react";

import type { AuditRunRequest } from "../api/types";
import { useAuditRun, type AuditRunner, type AuditRunState } from "../hooks/useAuditRun";

const STORAGE_KEY = "auditgraph.dataset";

export interface DatasetContextValue {
  /** The dataset every page works on; ``null`` until the user chooses one. */
  dataset: AuditRunRequest | null;
  /** The deterministic audit run for ``dataset``, shared by all pages. */
  audit: AuditRunState;
  chooseDataset: (dataset: AuditRunRequest) => void;
  rerun: () => void;
}

const DatasetContext = createContext<DatasetContextValue | null>(null);

/** Reads a stored dataset reference; anything malformed is ignored. */
export function readStoredDataset(raw: string | null): AuditRunRequest | null {
  if (!raw) return null;
  try {
    const value: unknown = JSON.parse(raw);
    if (typeof value !== "object" || value === null) return null;
    const record = value as Record<string, unknown>;
    if (record.source === "database") return { source: "database" };
    if (
      record.source === "generated" &&
      Number.isSafeInteger(record.seed) &&
      (record.seed as number) >= 0 &&
      (record.size === "small" || record.size === "standard")
    ) {
      return { source: "generated", seed: record.seed as number, size: record.size };
    }
  } catch {
    return null;
  }
  return null;
}

export function DatasetProvider({ runner, children }: { runner: AuditRunner; children: ReactNode }) {
  const [dataset, setDataset] = useState<AuditRunRequest | null>(() =>
    readStoredDataset(window.localStorage.getItem(STORAGE_KEY)),
  );
  const { state, run } = useAuditRun(runner);

  useEffect(() => {
    if (dataset) {
      window.localStorage.setItem(STORAGE_KEY, JSON.stringify(dataset));
      void run(dataset);
    }
  }, [dataset, run]);

  const chooseDataset = useCallback((next: AuditRunRequest) => setDataset({ ...next }), []);
  const rerun = useCallback(() => {
    if (dataset) void run(dataset);
  }, [dataset, run]);

  const value = useMemo(
    () => ({ dataset, audit: state, chooseDataset, rerun }),
    [dataset, state, chooseDataset, rerun],
  );
  return <DatasetContext.Provider value={value}>{children}</DatasetContext.Provider>;
}

export function useDataset(): DatasetContextValue {
  const value = useContext(DatasetContext);
  if (!value) {
    throw new Error("useDataset must be used inside a DatasetProvider");
  }
  return value;
}

/** A stable string identifying a dataset reference, for use as a cache key. */
export function datasetKey(dataset: AuditRunRequest | null): string | null {
  if (!dataset) return null;
  return dataset.source === "generated"
    ? `generated:${dataset.seed}:${dataset.size ?? "small"}`
    : "database";
}
