import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import type { ReactNode } from "react";
import { setSignedOutHandler } from "../api/client";
import { isApiError } from "../api/errors";
import { ConfirmProvider } from "../components/ConfirmDialog";
import { ToastProvider } from "../components/Toasts";
import { CalmProvider } from "../glyph/CalmBlock";
import { GlyphBackground } from "../glyph/GlyphBackground";
import { MotionProvider } from "../glyph/MotionProvider";
import { MotionSwitch } from "../glyph/MotionSwitch";
import { loginUrl } from "../lib/safeNext";
import { SkipLink } from "../shell/SkipLink";
import { ThemeModeProvider } from "../theme/ThemeModeProvider";

/** How long unused query results stay cached (ms). */
export const GC_MS = 5 * 60 * 1000;

/**
 * @return the query client with the app's defaults: data is stale at once, kept 5 minutes,
 *         and retried (twice) only after a network failure, never after a refusal
 */
export function createQueryClient(): QueryClient {
  return new QueryClient({
    defaultOptions: {
      queries: {
        staleTime: 0,
        gcTime: GC_MS,
        refetchOnWindowFocus: false,
        retry: (failures, error) => !isApiError(error) && failures < 2,
      },
      mutations: { retry: false },
    },
  });
}

/** What the signed-out handler needs from the router. */
export interface Navigator {
  navigate: (to: string, options?: { replace?: boolean }) => unknown;
  state: { location: { pathname: string; search: string } };
}

/**
 * Installs the reaction to any 401: drop every cached document and go to /login?next=, which
 * comes back to the current page after signing in.
 *
 * @param client the query client
 * @param router the router
 */
export function installSignedOut(client: QueryClient, router: Navigator): void {
  setSignedOutHandler(() => {
    const { pathname, search } = router.state.location;
    client.clear();
    if (pathname !== "/login") {
      void router.navigate(loginUrl(pathname + search), { replace: true });
    }
  });
}

/**
 * Every provider, outermost first: queries, theme, motion, toasts, confirm
 * dialogs and the calm zone. The skip link, glyph field and Motion switch are mounted here
 * once, above the router, so route changes never re-create them; the toast region follows the
 * app.
 *
 * @param props.client the query client
 * @param props.children the router
 * @return the provided app
 */
export function Providers({ client, children }: { client: QueryClient; children: ReactNode }) {
  return (
    <QueryClientProvider client={client}>
      <ThemeModeProvider>
        <MotionProvider>
          <ToastProvider>
            <ConfirmProvider>
              <CalmProvider>
                <SkipLink />
                <GlyphBackground />
                <MotionSwitch />
                {children}
              </CalmProvider>
            </ConfirmProvider>
          </ToastProvider>
        </MotionProvider>
      </ThemeModeProvider>
    </QueryClientProvider>
  );
}
