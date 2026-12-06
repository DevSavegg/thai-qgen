import { useEffect } from "react";
import { useLocation } from "react-router";

/**
 * Brings the element named by the URL hash (#item-12, #scenario-3, #practice, #tune-grounded)
 * into view and moves focus to it, once the page's content is there.
 *
 * @param ready true once the content that holds the anchors has rendered
 * @return nothing; the hash is handled on each change while ready
 */
export function useHashScroll(ready: boolean): void {
  const { hash } = useLocation();
  useEffect(() => {
    if (!ready || hash.length < 2) {
      return;
    }
    let id: string;
    try {
      id = decodeURIComponent(hash.slice(1));
    } catch {
      return;
    }
    const target = document.getElementById(id);
    if (!target) {
      return;
    }
    if (!target.hasAttribute("tabindex") && !target.matches("a[href], button, input, select, textarea, summary")) {
      target.setAttribute("tabindex", "-1");
    }
    target.scrollIntoView?.({ block: "start" });
    target.focus({ preventScroll: true });
  }, [hash, ready]);
}
