import { AuditRunForm } from "../components/AuditRunForm";
import { FindingsTable } from "../components/FindingsTable";
import { RuleSummaryChart } from "../components/RuleSummaryChart";
import { EmptyState, ErrorState, LoadingState } from "../components/StatusMessage";
import { useAuditRun, type AuditRunner } from "../hooks/useAuditRun";

/** Runs the deterministic audit on a generated dataset and lists the findings. */
export function FindingsPage({ client }: { client: AuditRunner }) {
  const { state, run } = useAuditRun(client);

  return (
    <section className="page">
      <div className="page__intro">
        <h2>Findings</h2>
        <p>
          Generate a synthetic dataset from a seed and run every enabled audit rule. Each
          finding lists the stored records it is based on.
        </p>
      </div>

      <AuditRunForm disabled={state.status === "loading"} onSubmit={(request) => void run(request)} />

      {state.status === "idle" ? (
        <EmptyState title="No audit has been run yet">
          Choose a seed and run the audit to see findings.
        </EmptyState>
      ) : null}

      {state.status === "loading" ? <LoadingState message="Running audit rules…" /> : null}

      {state.status === "error" ? (
        <ErrorState
          title={state.error.unreachable ? "API unreachable" : "The audit could not be run"}
          message={
            state.error.ruleId
              ? `${state.error.message} (rule: ${state.error.ruleId})`
              : state.error.message
          }
          onRetry={() => void run(state.request)}
        />
      ) : null}

      {state.status === "success" ? (
        <div className="results">
          <p className="results__summary">
            Dataset <code>{state.result.dataset_id}</code>: {state.result.finding_count}{" "}
            {state.result.finding_count === 1 ? "finding" : "findings"} from{" "}
            {state.result.rule_summaries.filter((summary) => summary.enabled).length} rules.
          </p>
          {state.result.findings.length === 0 ? (
            <EmptyState title="No findings">
              The enabled rules raised no concerns for this dataset.
            </EmptyState>
          ) : (
            <>
              <RuleSummaryChart summaries={state.result.rule_summaries} />
              <FindingsTable findings={state.result.findings} />
            </>
          )}
        </div>
      ) : null}
    </section>
  );
}
