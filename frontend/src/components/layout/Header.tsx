import type { ReactNode } from "react";

/** Top bar: navigation toggle on small screens, context title and actions. */
export function Header({
  title,
  onToggleNavigation,
  actions,
}: {
  title: string;
  onToggleNavigation: () => void;
  actions?: ReactNode;
}) {
  return (
    <div className="header">
      <button
        type="button"
        className="header__menu"
        aria-controls="main-navigation"
        aria-label="Toggle navigation"
        onClick={onToggleNavigation}
      >
        <span aria-hidden="true">☰</span>
      </button>
      <span className="header__title">{title}</span>
      <div className="header__actions">{actions}</div>
    </div>
  );
}
