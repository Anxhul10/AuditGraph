import { useState, type ReactNode } from "react";

/** Page frame: sidebar, header and main content. Holds no business logic. */
export function AppShell({
  sidebar,
  header,
  footer,
  children,
}: {
  sidebar: (close: () => void) => ReactNode;
  header: (toggleNavigation: () => void) => ReactNode;
  footer?: ReactNode;
  children: ReactNode;
}) {
  const [navigationOpen, setNavigationOpen] = useState(false);
  const close = () => setNavigationOpen(false);

  return (
    <div className={`shell${navigationOpen ? " shell--nav-open" : ""}`}>
      <aside className="shell__sidebar" id="main-navigation">
        {sidebar(close)}
      </aside>
      {navigationOpen ? (
        <button
          type="button"
          className="shell__backdrop"
          aria-label="Close navigation"
          onClick={close}
        />
      ) : null}
      <div className="shell__body">
        <header className="shell__header">{header(() => setNavigationOpen((open) => !open))}</header>
        <main className="shell__main" id="main-content">
          {children}
        </main>
        {footer ? <footer className="shell__footer">{footer}</footer> : null}
      </div>
    </div>
  );
}
