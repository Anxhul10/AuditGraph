import { Fragment, useState } from "react";

import type { Finding } from "../api/types";
import { evidenceReference } from "../format";
import { FindingDetail } from "./FindingDetail";

export function FindingsTable({ findings }: { findings: Finding[] }) {
  const [openId, setOpenId] = useState<string | null>(null);

  return (
    <table className="findings">
      <thead>
        <tr>
          <th scope="col">Severity</th>
          <th scope="col">Finding</th>
          <th scope="col">Evidence</th>
          <th scope="col" className="findings__numeric">
            Risk
          </th>
          <th scope="col">
            <span className="visually-hidden">Details</span>
          </th>
        </tr>
      </thead>
      <tbody>
        {findings.map((finding) => {
          const open = openId === finding.finding_id;
          const detailId = `detail-${finding.finding_id}`;
          return (
            <Fragment key={finding.finding_id}>
              <tr data-finding-id={finding.finding_id}>
                <td>
                  <span className={`severity severity--${finding.severity}`}>
                    {finding.severity}
                  </span>
                </td>
                <td className="findings__summary">
                  <div className="findings__meta">
                    <code className="findings__id">{finding.finding_id}</code>
                    <span className="findings__rule">{finding.rule_id}</span>
                  </div>
                  <strong className="findings__title">{finding.title}</strong>
                  <p className="findings__description">{finding.description}</p>
                </td>
                <td>
                  <ul className="findings__evidence" aria-label="Evidence references">
                    {finding.evidence.map((evidence) => (
                      <li key={evidence.evidence_id}>
                        <code>{evidenceReference(evidence)}</code>
                      </li>
                    ))}
                  </ul>
                </td>
                <td className="findings__numeric">{finding.risk_score.toFixed(2)}</td>
                <td>
                  <button
                    type="button"
                    className="button button--link"
                    aria-expanded={open}
                    aria-controls={detailId}
                    onClick={() => setOpenId(open ? null : finding.finding_id)}
                  >
                    {open ? "Hide evidence" : "Show evidence"}
                  </button>
                </td>
              </tr>
              {open ? (
                <tr id={detailId} className="findings__detail-row">
                  <td colSpan={5}>
                    <FindingDetail finding={finding} />
                  </td>
                </tr>
              ) : null}
            </Fragment>
          );
        })}
      </tbody>
    </table>
  );
}
