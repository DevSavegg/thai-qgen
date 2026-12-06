import { Suspense } from "react";
import { Outlet, useLocation } from "react-router";
import { PageLoading } from "../components/PageLoading";
import { Wordmark } from "../components/Wordmark";
import { CalmBlock } from "../glyph/CalmBlock";
import { usePageKey, useRouteFocus } from "./useRouteFocus";

/**
 * The bare shell of the practice pages: the wordmark without a link and the page
 * as the calm block. No sidebar, no account menu.
 *
 * @return the shell around the current practice page
 */
export function PublicShell() {
  const location = useLocation();
  useRouteFocus(location.pathname, location.hash);
  usePageKey("practice");
  return (
    <main id="main" tabIndex={-1} className="public" data-page="practice">
      <div className="public-brand">
        <Wordmark link={false} />
      </div>
      <CalmBlock className="page">
        <Suspense fallback={<PageLoading />}>
          <Outlet />
        </Suspense>
      </CalmBlock>
    </main>
  );
}
