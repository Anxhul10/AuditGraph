import { useCallback, useEffect, useRef, useState } from "react";

import { ApiError } from "../api/client";
import type { AuditRunRequest, AuditRunResponse } from "../api/types";

export interface AuditRunner {
  runAudit(request: AuditRunRequest): Promise<AuditRunResponse>;
}

export type AuditRunState =
  | { status: "idle" }
  | { status: "loading"; request: AuditRunRequest }
  | { status: "success"; request: AuditRunRequest; result: AuditRunResponse }
  | { status: "error"; request: AuditRunRequest; error: ApiError };

/** Runs audits through ``runner``; only the most recent request may update the state. */
export function useAuditRun(runner: AuditRunner): {
  state: AuditRunState;
  run: (request: AuditRunRequest) => Promise<void>;
} {
  const [state, setState] = useState<AuditRunState>({ status: "idle" });
  const latestRequest = useRef(0);
  const mounted = useRef(true);

  useEffect(() => {
    mounted.current = true;
    return () => {
      mounted.current = false;
    };
  }, []);

  const run = useCallback(
    async (request: AuditRunRequest) => {
      const requestNumber = ++latestRequest.current;
      setState({ status: "loading", request });
      const isCurrent = () => mounted.current && requestNumber === latestRequest.current;
      try {
        const result = await runner.runAudit(request);
        if (isCurrent()) {
          setState({ status: "success", request, result });
        }
      } catch (error) {
        if (isCurrent()) {
          const apiError =
            error instanceof ApiError
              ? error
              : new ApiError(error instanceof Error ? error.message : String(error), 0);
          setState({ status: "error", request, error: apiError });
        }
      }
    },
    [runner],
  );

  return { state, run };
}
