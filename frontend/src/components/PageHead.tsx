import type { ReactNode } from "react";
import type { Lang } from "../api/types";

/**
 * The head of a page: an optional back link, an eyebrow, the <h1>, a lede and actions. Route
 * changes move focus to the <h1> (it is focusable with tabindex -1).
 *
 * @param props.title the heading
 * @param props.lang the heading's language when it is lesson text
 * @param props.eyebrow a short label above the heading
 * @param props.lede a sentence under the heading
 * @param props.actions buttons beside the heading
 * @param props.crumbs a back link above everything
 * @param props.display true for the large home heading
 * @param props.className extra classes on the header
 * @return the page head
 */
export function PageHead({
  title,
  lang,
  eyebrow,
  lede,
  actions,
  crumbs,
  display = false,
  className,
}: {
  title: ReactNode;
  lang?: Lang | null;
  eyebrow?: ReactNode;
  lede?: ReactNode;
  actions?: ReactNode;
  crumbs?: ReactNode;
  display?: boolean;
  className?: string;
}) {
  return (
    <header className={`page-head${className ? ` ${className}` : ""}`}>
      {crumbs ? (
        <nav className="crumbs" aria-label="Back">
          {crumbs}
        </nav>
      ) : null}
      <div className="page-head-row">
        <div className="page-head-text">
          {eyebrow ? <p className="eyebrow">{eyebrow}</p> : null}
          <h1 lang={lang ?? undefined} tabIndex={-1} className={display ? "display" : undefined}>
            {title}
          </h1>
          {lede ? <p className="lede">{lede}</p> : null}
        </div>
        {actions ? <div className="page-actions">{actions}</div> : null}
      </div>
    </header>
  );
}
