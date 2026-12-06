import type { MouseEvent } from "react";
import { useT } from "../i18n";

/**
 * The first focusable element of every shell: "Skip to content", shown on focus. It moves
 * focus to <main id="main"> without changing the address.
 *
 * @return the skip link
 */
export function SkipLink() {
  const t = useT().common.shell;
  const skip = (event: MouseEvent<HTMLAnchorElement>) => {
    const main = document.getElementById("main");
    if (main) {
      event.preventDefault();
      main.focus();
      main.scrollIntoView?.({ block: "start" });
    }
  };
  return (
    <a className="skip-link" href="#main" onClick={skip}>
      {t.skip}
    </a>
  );
}
