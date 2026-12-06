import { useEffect, useRef } from "react";

/**
 * After a route change (not the first page load), moves focus to the page's <h1>, or to
 * <main> when there is none yet, so screen readers start at the new page. A URL hash is left
 * to useHashScroll.
 *
 * @param pathname the current path
 * @param hash the current hash
 */
export function useRouteFocus(pathname: string, hash: string): void {
  // The last path focus was handled for: the first page load (and StrictMode's second effect
  // run) keeps the browser's own focus.
  const last = useRef(pathname);
  useEffect(() => {
    if (last.current === pathname) {
      return;
    }
    last.current = pathname;
    if (hash.length > 1) {
      return;
    }
    const main = document.getElementById("main");
    const heading = main?.querySelector<HTMLElement>("h1");
    (heading ?? main)?.focus({ preventScroll: false });
    // Only a new path moves focus; a hash change alone does not.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [pathname]);
}

/**
 * Keeps <html data-page> on the current page key.
 *
 * @param page the page key
 */
export function usePageKey(page: string): void {
  useEffect(() => {
    document.documentElement.dataset.page = page;
  }, [page]);
}
