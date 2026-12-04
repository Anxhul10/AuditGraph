import type { Finding } from "../api/types";
import { formatValue } from "../format";

export function FindingDetail({ finding }: { finding: Finding }) {
  return (
    <div className="finding-detail">
      <h4>Affected entities</h4>
      <ul className="finding-detail__entities">
        {finding.entities.map((entity) => (
          <li key={`${entity.entity_type}:${entity.entity_id}`}>
            <span className="tag">{entity.entity_type}</span> {entity.entity_id}
          </li>
        ))}
      </ul>

      <h4>Evidence</h4>
      <ol className="finding-detail__evidence">
        {finding.evidence.map((item) => (
          <li key={item.evidence_id}>
            <p>
              <span className="tag">{item.source_table}</span> {item.source_record_id}
            </p>
            <p className="finding-detail__explanation">{item.explanation}</p>
            <table className="fields">
              <tbody>
                {item.fields.map((field) => (
                  <tr key={field.field}>
                    <th scope="row">{field.field}</th>
                    <td>{formatValue(field)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </li>
        ))}
      </ol>

      {finding.metrics.length > 0 ? (
        <>
          <h4>Metrics</h4>
          <table className="fields">
            <tbody>
              {finding.metrics.map((metric) => (
                <tr key={metric.name}>
                  <th scope="row">{metric.name}</th>
                  <td>{formatValue(metric)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </>
      ) : null}
    </div>
  );
}
