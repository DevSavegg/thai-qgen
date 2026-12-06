import { Suspense, type ReactNode } from "react";
import { Outlet, useLocation } from "react-router";
import { PageLoading } from "../components/PageLoading";
import { Wordmark } from "../components/Wordmark";
import { CalmBlock } from "../glyph/CalmBlock";
import { usePageKey, useRouteFocus } from "./useRouteFocus";

/**
 * The bare shell of the sign-in pages: no sidebar or account menu; a centred calm
 * stage with the wordmark and the page's card.
 *
 * @return the shell around the current sign-in page
 */
export function AuthShell() {
  const location = useLocation();
  useRouteFocus(location.pathname, location.hash);
  usePageKey("auth");
  return (
    <main id="main" tabIndex={-1} className="auth" data-page="auth">
      <CalmBlock className="auth-stage">
        <div className="auth-brand">
          <Wordmark />
        </div>
        <Suspense fallback={<PageLoading />}>
          <Outlet />
        </Suspense>
      </CalmBlock>
    </main>
  );
}

/**
 * The card of a sign-in page: a labelled panel with the heading, an optional lede, the
 * content, and an optional foot line under the card.
 *
 * @param props.title the heading (also the card's accessible name)
 * @param props.lede a sentence under the heading
 * @param props.children the notices and the form
 * @param props.foot a line under the card
 * @return the card
 */
export function AuthCard({
  title,
  lede,
  children,
  foot,
}: {
  title: string;
  lede?: ReactNode;
  children?: ReactNode;
  foot?: ReactNode;
}) {
  return (
    <>
      <section className="auth-card panel" aria-label={title}>
        <h1 tabIndex={-1}>{title}</h1>
        {lede ? <p className="lede">{lede}</p> : null}
        {children}
      </section>
      {foot ? <p className="auth-foot">{foot}</p> : null}
    </>
  );
}
