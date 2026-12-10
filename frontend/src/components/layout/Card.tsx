import type { ReactNode } from "react";

/** A titled surface. ``tone`` marks AI-generated or human-decision content. */
export function Card({
  title,
  subtitle,
  actions,
  tone = "default",
  children,
  className = "",
}: {
  title?: ReactNode;
  subtitle?: ReactNode;
  actions?: ReactNode;
  tone?: "default" | "ai" | "human" | "warning";
  children: ReactNode;
  className?: string;
}) {
  return (
    <section className={`card card--${tone} ${className}`.trim()}>
      {title || actions ? (
        <div className="card__header">
          <div>
            {title ? <h2 className="card__title">{title}</h2> : null}
            {subtitle ? <p className="card__subtitle">{subtitle}</p> : null}
          </div>
          {actions ? <div className="card__actions">{actions}</div> : null}
        </div>
      ) : null}
      <div className="card__body">{children}</div>
    </section>
  );
}

/** One headline number. ``value`` must come from real data; pass ``null`` when unknown. */
export function StatCard({
  label,
  value,
  hint,
}: {
  label: string;
  value: number | string | null;
  hint?: ReactNode;
}) {
  return (
    <div className="stat">
      <div className="stat__label">{label}</div>
      <div className="stat__value">{value ?? "—"}</div>
      {hint ? <div className="stat__hint">{hint}</div> : null}
    </div>
  );
}

export function Badge({
  children,
  variant = "neutral",
}: {
  children: ReactNode;
  variant?:
    | "neutral"
    | "high"
    | "medium"
    | "low"
    | "ai"
    | "human"
    | "verified"
    | "rejected"
    | "exact"
    | "fuzzy";
}) {
  return <span className={`badge badge--${variant}`}>{children}</span>;
}

/** Responsive grid of children; ``min`` is the smallest column width in px. */
export function Grid({ children, min = 280 }: { children: ReactNode; min?: number }) {
  return (
    <div className="grid" style={{ gridTemplateColumns: `repeat(auto-fit, minmax(min(${min}px, 100%), 1fr))` }}>
      {children}
    </div>
  );
}
