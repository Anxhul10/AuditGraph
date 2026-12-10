import type { Investigation } from "../../api/types";
import { formatDateTime, humanize } from "../../format";
import { Badge } from "../layout/Card";
import { ErrorState } from "../StatusMessage";

/**
 * One stored AI investigation. Verified facts, rejected claims and AI interpretation are
 * kept visibly apart; the recommendation is labelled as AI advice, never a decision.
 */
export function ReportView({ investigation, markdownUrl }: { investigation: Investigation; markdownUrl: string }) {
  const meta = (
    <p className="claim__meta">
      {investigation.investigation_id} · requested by {investigation.requested_by} ·{" "}
      <time dateTime={investigation.created_at}>{formatDateTime(investigation.created_at)}</time> ·{" "}
      {investigation.provider} / {investigation.model}
    </p>
  );
  if (investigation.status !== "completed" || !investigation.report) {
    return (
      <div className="stack">
        <ErrorState
          title={
            investigation.status === "provider_error"
              ? "The AI provider failed; no report was produced"
              : "The AI reply was malformed and was not used"
          }
          message={investigation.error ?? "No report is available."}
        />
        {investigation.reply_excerpt ? (
          <details>
            <summary className="small">Unused reply excerpt</summary>
            <pre className="small mono" style={{ whiteSpace: "pre-wrap" }}>
              {investigation.reply_excerpt}
            </pre>
          </details>
        ) : null}
        {meta}
      </div>
    );
  }
  const report = investigation.report;
  return (
    <div className="stack" aria-label="AI investigation report">
      <p className="notice">{report.disclaimer}</p>
      {meta}

      <section aria-labelledby="facts">
        <h3 id="facts" className="section-label">
          Verified facts ({report.verified_facts.length})
        </h3>
        {report.verified_facts.length === 0 ? (
          <p className="muted small">No claim could be verified against stored records.</p>
        ) : (
          report.verified_facts.map((fact) => (
            <article key={fact.claim_id} className="claim claim--verified">
              <div className="claim__head">
                <Badge variant="verified">Verified</Badge>
                <span className="small muted">
                  {fact.claim_id} · {humanize(fact.claim_type)}
                </span>
              </div>
              <p className="claim__statement">{fact.statement}</p>
              <p className="claim__meta">
                Supported by:{" "}
                {[...fact.supporting_evidence.map((e) => `${e.evidence_id} (${e.source_table}/${e.source_record_id})`), ...fact.supporting_transactions].join(", ")}
              </p>
              {fact.values.length > 0 ? (
                <ul>
                  {fact.values.map((v) => (
                    <li key={v.name}>
                      <code>{v.name}</code> = {v.value} {v.unit} (from {v.source})
                    </li>
                  ))}
                </ul>
              ) : null}
            </article>
          ))
        )}
      </section>

      <section aria-labelledby="rejected">
        <h3 id="rejected" className="section-label">
          Rejected or unsupported claims ({report.rejected_claims.length})
        </h3>
        {report.rejected_claims.length === 0 ? (
          <p className="muted small">None.</p>
        ) : (
          report.rejected_claims.map((claim) => (
            <article key={claim.claim_id} className="claim claim--rejected">
              <div className="claim__head">
                <Badge variant="rejected">{claim.unsupported ? "Unsupported" : "Rejected"}</Badge>
                <span className="small muted">
                  {claim.claim_id} · {humanize(claim.claim_type)}
                </span>
              </div>
              <p className="claim__statement">{claim.statement}</p>
              <ul>
                {claim.reasons.map((reason) => (
                  <li key={reason}>{reason}</li>
                ))}
              </ul>
            </article>
          ))
        )}
      </section>

      <section aria-labelledby="ai-text">
        <h3 id="ai-text" className="section-label">
          AI interpretation (unverified)
        </h3>
        {report.ai_interpretation.map((item, index) => (
          <article key={`${item.source}-${item.claim_id ?? index}`} className="claim claim--ai">
            <div className="claim__head">
              <Badge variant="ai">AI-generated</Badge>
              <span className="small muted">
                {item.claim_id ? `${item.claim_id} · ` : ""}
                {humanize(item.source)}
              </span>
            </div>
            <p className="claim__statement">{item.text}</p>
          </article>
        ))}
      </section>

      <section aria-labelledby="recommendation" className="claim claim--ai">
        <h3 id="recommendation" className="section-label">
          AI-suggested review action (not a decision)
        </h3>
        <p className="claim__statement">
          <Badge variant="ai">AI suggestion</Badge> {humanize(report.recommendation.suggested_action)}
          {" · "}
          {report.recommendation.accepted_by_verifier
            ? "accepted by the verifier"
            : "not accepted by the verifier"}
        </p>
        {report.recommendation.verifier_issues.length > 0 ? (
          <ul>
            {report.recommendation.verifier_issues.map((issue) => (
              <li key={issue}>{issue}</li>
            ))}
          </ul>
        ) : null}
        <p className="claim__meta">{report.recommendation.human_decision}</p>
      </section>

      {report.risk_indicators.length > 0 ? (
        <section aria-labelledby="risk">
          <h3 id="risk" className="section-label">
            Risk indicators
          </h3>
          <ul className="small">
            {report.risk_indicators.map((risk) => (
              <li key={risk.relationship_id}>
                {humanize(risk.basis)}: {risk.vendor_ids.join(", ")} ({risk.risk_level}; contributing:{" "}
                {risk.contributing.map(humanize).join(", ") || "none"})
              </li>
            ))}
          </ul>
        </section>
      ) : null}

      <p className="small">
        <a href={markdownUrl} target="_blank" rel="noreferrer">
          Open the report as Markdown
        </a>{" "}
        · report {report.report_id}
      </p>
    </div>
  );
}
