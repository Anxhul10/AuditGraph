import { useCallback, useEffect, useRef, useState } from "react";

import { ApiError } from "../api/client";

export type ResourceState<T> =
  | { status: "loading" }
  | { status: "success"; data: T }
  | { status: "error"; error: ApiError };

export function toApiError(error: unknown): ApiError {
  return error instanceof ApiError
    ? error
    : new ApiError(error instanceof Error ? error.message : String(error), 0);
}

/**
 * Loads data with ``load`` whenever ``key`` changes. Only the latest request may update
 * the state; ``reload`` runs the current request again.
 */
export function useResource<T>(
  key: string | null,
  load: () => Promise<T>,
): ResourceState<T> & { reload: () => void } {
  const [state, setState] = useState<ResourceState<T>>({ status: "loading" });
  const [attempt, setAttempt] = useState(0);
  const latest = useRef(0);
  const loader = useRef(load);
  loader.current = load;

  useEffect(() => {
    if (key === null) {
      return;
    }
    const request = ++latest.current;
    setState({ status: "loading" });
    loader.current().then(
      (data) => {
        if (request === latest.current) setState({ status: "success", data });
      },
      (error: unknown) => {
        if (request === latest.current) setState({ status: "error", error: toApiError(error) });
      },
    );
    return () => {
      latest.current += 1;
    };
  }, [key, attempt]);

  const reload = useCallback(() => setAttempt((value) => value + 1), []);
  return { ...state, reload };
}
