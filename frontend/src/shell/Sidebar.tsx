import type { RefObject } from "react";
import { Link } from "react-router";
import { Icon } from "../components/Icon";
import { Wordmark } from "../components/Wordmark";
import { useT } from "../i18n";
import type { Section } from "./place";
import { RecentSets } from "./RecentSets";
import { ThemeSwitch } from "./ThemeSwitch";

/**
 * The sidebar: wordmark, "New question set", the Sections nav, Recent, then How it
 * works and the theme switch at the foot. Under 900 px it is the drawer.
 *
 * @param props.active the current section, or null
 * @param props.setId the set the page is about, or null
 * @param props.open true while the drawer is open
 * @param props.onClose closes the drawer (the close button; focus returns to Menu)
 * @param props.onNavigate called when a link inside is followed (the drawer then closes)
 * @param props.sidebar receives the element
 * @return the aside
 */
export function Sidebar({
  active,
  setId,
  open,
  onClose,
  onNavigate,
  sidebar,
}: {
  active: Section | null;
  setId: number | null;
  open: boolean;
  onClose: () => void;
  onNavigate: () => void;
  sidebar: RefObject<HTMLElement | null>;
}) {
  const t = useT().common.shell;
  const current = (section: Section) => (active === section ? ("page" as const) : undefined);
  return (
    <aside
      id="sidebar"
      className="sidebar"
      aria-label={t.mainLabel}
      data-open={open ? "" : undefined}
      ref={sidebar}
      onClick={(event) => {
        if ((event.target as Element).closest("a[href]")) {
          onNavigate();
        }
      }}
    >
      <div className="sidebar-head">
        <Wordmark />
        <button type="button" className="icon-button drawer-close" aria-label={t.closeMenu} onClick={onClose}>
          <Icon name="close" />
        </button>
      </div>
      <Link className="button new-set" to="/" aria-current={current("new")}>
        <Icon name="plus" />
        <span>{t.newSet}</span>
      </Link>
      <nav className="sections" aria-label={t.sectionsLabel}>
        <ul>
          <li>
            <Link className="nav-link" to="/jobs" aria-current={current("sets")}>
              <Icon name="stack" />
              <span>{t.sets}</span>
            </Link>
          </li>
          <li>
            <Link className="nav-link" to="/lessons" aria-current={current("lessons")}>
              <Icon name="book" />
              <span>{t.lessons}</span>
            </Link>
          </li>
        </ul>
      </nav>
      <RecentSets currentId={setId} />
      <div className="sidebar-foot">
        <Link className="nav-link" to="/how-it-works" aria-current={current("how")}>
          <Icon name="compass" />
          <span>{t.howItWorks}</span>
        </Link>
        <ThemeSwitch />
      </div>
    </aside>
  );
}
