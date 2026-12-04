import type { Finding, TypedValue } from "../api/types";

export function formatValue({ value, kind }: TypedValue): string {
  if (value === null || kind === "null") {
    return "—";
  }
  if (kind === "boolean") {
    return value ? "yes" : "no";
  }
  if (kind === "float" && typeof value === "number") {
    return value.toLocaleString(undefined, { maximumFractionDigits: 4 });
  }
  // Decimals arrive as exact strings and are shown unchanged.
  return String(value);
}

export function FindingDetail({ finding }: { finding: Finding }) {
  return (
    <div className="finding-detail">
      <p className="finding-detail__description">{finding.description}</p>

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
