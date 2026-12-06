import type { ReactNode } from "react";
import { Link } from "react-router";

/**
 * One row of a list (lessons, sets, invites, reset links): a title, meta lines and actions.
 *
 * @param props.title the row's name
 * @param props.to where the title links, or undefined for plain text
 * @param props.titleLang the title's language when it is lesson text
 * @param props.badge a chip after the title
 * @param props.meta a muted line under the title
 * @param props.sub a smaller line under that
 * @param props.actions buttons at the end
 * @param props.children anything else inside the main column (a copy field, a progress bar)
 * @param props.id the element id (for hash links)
 * @return an <li> row card
 */
export function RowCard({
  title,
  to,
  titleLang,
  badge,
  meta,
  sub,
  actions,
  children,
  id,
}: {
  title: ReactNode;
  to?: string;
  titleLang?: string | null;
  badge?: ReactNode;
  meta?: ReactNode;
  sub?: ReactNode;
  actions?: ReactNode;
  children?: ReactNode;
  id?: string;
}) {
  const lang = titleLang ?? undefined;
  return (
    <li className="row-card" id={id}>
      <div className="row-main">
        <p className="m-0">
          {to ? (
            <Link className="row-title" to={to} lang={lang}>
              {title}
            </Link>
          ) : (
            <span className="row-title" lang={lang}>
              {title}
            </span>
          )}
          {badge}
        </p>
        {meta ? <p className="row-meta">{meta}</p> : null}
        {sub ? <p className="row-sub">{sub}</p> : null}
        {children}
      </div>
      {actions ? <div className="row-actions">{actions}</div> : null}
    </li>
  );
}

/**
 * @param props.children RowCard items
 * @param props.label an accessible name for the list
 * @return the list that holds row cards
 */
export function RowList({ children, label }: { children: ReactNode; label?: string }) {
  return (
    <ul className="row-list" aria-label={label}>
      {children}
    </ul>
  );
}
