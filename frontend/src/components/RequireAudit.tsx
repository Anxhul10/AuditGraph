import type { ReactNode } from "react";

import type { AuditRunRequest, AuditRunResponse } from "../api/types";
import { useDataset } from "../app/DatasetContext";
import { EmptyState, ErrorState, LoadingState } from "./StatusMessage";

/** Renders ``children`` with the shared audit run, or the state explaining its absence. */
export function RequireAudit({
  children,
}: {
  children: (audit: AuditRunResponse, dataset: AuditRunRequest) => ReactNode;
}) {
  const { dataset, audit, rerun } = useDataset();
  if (!dataset || audit.status === "idle") {
    return (
      <EmptyState title="No dataset selected">
        Choose a generated seed or the configured database in the header and run the audit.
        Nothing is shown until real audit results exist.
      </EmptyState>
    );
  }
  if (audit.status === "loading") {
    return <LoadingState message="Running the deterministic audit rules…" />;
  }
  if (audit.status === "error") {
    return (
      <ErrorState
        title={audit.error.unreachable ? "The AuditGraph API is unreachable" : "The audit could not be run"}
        message={
          audit.error.ruleId ? `${audit.error.message} (rule: ${audit.error.ruleId})` : audit.error.message
        }
        onRetry={rerun}
      />
    );
  }
  return <>{children(audit.result, dataset)}</>;
}
