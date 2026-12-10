export interface NavigationItem {
  id: string;
  label: string;
  href: string;
  description: string;
}

/** Brand and primary navigation. */
export function Sidebar({
  items,
  activeId,
  onNavigate,
}: {
  items: NavigationItem[];
  activeId: string;
  onNavigate?: () => void;
}) {
  return (
    <div className="sidebar">
      <div className="sidebar__brand">
        <span className="sidebar__logo" aria-hidden="true">
          AG
        </span>
        <div>
          <div className="sidebar__name">AuditGraph</div>
          <div className="sidebar__tagline">Audit risk intelligence</div>
        </div>
      </div>
      <nav aria-label="Main">
        <ul className="sidebar__nav">
          {items.map((item) => {
            const active = item.id === activeId;
            return (
              <li key={item.id}>
                <a
                  className={`sidebar__link${active ? " sidebar__link--active" : ""}`}
                  href={item.href}
                  aria-current={active ? "page" : undefined}
                  onClick={onNavigate}
                >
                  <span className="sidebar__label">{item.label}</span>
                  <span className="sidebar__description">{item.description}</span>
                </a>
              </li>
            );
          })}
        </ul>
      </nav>
    </div>
  );
}
