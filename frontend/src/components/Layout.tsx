import type { ReactNode } from "react";

export function Layout({ children }: { children: ReactNode }) {
  return (
    <div className="layout">
      <header className="layout__header">
        <div className="layout__brand">
          <span className="layout__logo" aria-hidden="true">
            AG
          </span>
          <div>
            <h1 className="layout__title">AuditGraph</h1>
            <p className="layout__subtitle">Deterministic audit findings for human review</p>
          </div>
        </div>
        <nav aria-label="Main">
          <span className="layout__nav-item layout__nav-item--active" aria-current="page">
            Findings
          </span>
        </nav>
      </header>
      <main className="layout__main">{children}</main>
      <footer className="layout__footer">
        Findings are concerns raised by rules for review. They are not fraud determinations.
      </footer>
    </div>
  );
}
