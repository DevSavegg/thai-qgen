import { useCallback, useEffect, useRef, useState, type RefObject } from "react";

/** The drawer layout applies below this width (px). */
export const DRAWER_BELOW = 900;
/** Delay before focus moves into the opened drawer (ms), after its slide starts. */
export const DRAWER_FOCUS_MS = 30;

/** The drawer's state and the elements it works with. */
export interface Drawer {
  open: boolean;
  /** Opens the drawer and moves focus to its first link or button. */
  show: () => void;
  /** Closes it; focus returns to the Menu button unless told otherwise. */
  hide: (returnFocus?: boolean) => void;
  /** The sidebar element. */
  sidebar: RefObject<HTMLElement | null>;
  /** The Menu button in the top bar. */
  menuButton: RefObject<HTMLButtonElement | null>;
}

/**
 * The sidebar as a drawer under 900 px. While open the page column and the top bar
 * are inert (so focus stays in the drawer), Escape closes it unless a menu took the key, and
 * focus returns to the Menu button. Growing past 900 px closes it without moving focus.
 *
 * @return the drawer controller
 */
export function useDrawer(): Drawer {
  const [open, setOpen] = useState(false);
  const sidebar = useRef<HTMLElement | null>(null);
  const menuButton = useRef<HTMLButtonElement | null>(null);

  const hide = useCallback((returnFocus = true) => {
    setOpen(false);
    if (returnFocus) {
      menuButton.current?.focus();
    }
  }, []);

  const show = useCallback(() => setOpen(true), []);

  useEffect(() => {
    if (!open) {
      return undefined;
    }
    const timer = window.setTimeout(() => {
      sidebar.current?.querySelector<HTMLElement>("a[href], button:not([hidden])")?.focus();
    }, DRAWER_FOCUS_MS);
    const onKey = (event: KeyboardEvent) => {
      if (event.key === "Escape" && !event.defaultPrevented) {
        event.preventDefault();
        hide(true);
      }
    };
    const wide = typeof window.matchMedia === "function" ? window.matchMedia(`(min-width: ${DRAWER_BELOW}px)`) : null;
    const onWide = () => {
      if (wide?.matches) {
        hide(false);
      }
    };
    document.addEventListener("keydown", onKey);
    wide?.addEventListener("change", onWide);
    return () => {
      window.clearTimeout(timer);
      document.removeEventListener("keydown", onKey);
      wide?.removeEventListener("change", onWide);
    };
  }, [open, hide]);

  return { open, show, hide, sidebar, menuButton };
}

/**
 * @param props.open true while the drawer is open
 * @param props.onClose closes the drawer
 * @return the dimmed layer behind the open drawer (a click on it closes the drawer)
 */
export function Scrim({ open, onClose }: { open: boolean; onClose: () => void }) {
  return <div className="scrim" hidden={!open} onClick={onClose} />;
}
