import { useEffect } from "react";
import { useT } from "../i18n";

/**
 * Sets the tab title to "{title} · Thai-QGen" while the page is shown.
 *
 * @param title the page's title, or null/undefined while it is still loading
 */
export function useDocumentTitle(title: string | null | undefined): void {
  const format = useT().common.app.title;
  useEffect(() => {
    if (title) {
      document.title = format(title);
    }
  }, [title, format]);
}
