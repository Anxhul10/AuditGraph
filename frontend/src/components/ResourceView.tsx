import type { ReactNode } from "react";

import type { ApiError } from "../api/client";
import type { ResourceState } from "../hooks/useResource";
import { ErrorState, LoadingState } from "./StatusMessage";

/** Plain-language title for an API failure. */
export function errorTitle(error: ApiError, what: string): string {
  if (error.unreachable) return "The AuditGraph API is unreachable";
  if (error.status === 404) return `${what} was not found`;
  if (error.status === 409) return `${what} is not available on this server`;
  if (error.status === 503) return `${what} is temporarily unavailable`;
  return `${what} could not be loaded`;
}

/** Loading, error and success rendering for one ``useResource`` result. */
export function ResourceView<T>({
  resource,
  what,
  loadingMessage,
  children,
}: {
  resource: ResourceState<T> & { reload: () => void };
  what: string;
  loadingMessage?: string;
  children: (data: T) => ReactNode;
}) {
  if (resource.status === "loading") {
    return <LoadingState message={loadingMessage ?? `Loading ${what.toLowerCase()}…`} />;
  }
  if (resource.status === "error") {
    return (
      <ErrorState
        title={errorTitle(resource.error, what)}
        message={resource.error.message}
        onRetry={resource.error.status === 404 ? undefined : resource.reload}
      />
    );
  }
  return <>{children(resource.data)}</>;
}
