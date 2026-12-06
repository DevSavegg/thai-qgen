import { useCallback, useEffect, useId, useRef, useState, type ReactNode } from "react";

/** Dispatched on document when a menu opens, so every other menu closes. */
const MENU_OPEN_EVENT = "qgen:menu-open";

/**
 * A button that opens a panel of links or actions (the account menu, the export menu). The
 * button carries aria-expanded and aria-controls; the panel is a plain list, not role=menu.
 * Opening one menu closes the others; a click outside closes it; a click on a .menu-item closes
 * it; Escape closes it and returns focus to the button (the event is then consumed, so the
 * drawer stays open).
 *
 * @param props.button the button's content
 * @param props.buttonClassName the button's classes
 * @param props.buttonLabel an accessible name for the button when its content is not enough
 * @param props.className classes on the wrapper (default "menu")
 * @param props.panelClassName extra classes on the panel
 * @param props.children the panel content, or a function that receives close()
 * @return the menu
 */
export function MenuButton({
  button,
  buttonClassName = "button",
  buttonLabel,
  className = "menu",
  panelClassName,
  children,
}: {
  button: ReactNode;
  buttonClassName?: string;
  buttonLabel?: string;
  className?: string;
  panelClassName?: string;
  children: ReactNode | ((close: () => void) => ReactNode);
}) {
  const panelId = useId();
  const [open, setOpen] = useState(false);
  const wrapper = useRef<HTMLDivElement>(null);
  const toggle = useRef<HTMLButtonElement>(null);

  const close = useCallback(() => setOpen(false), []);

  useEffect(() => {
    if (!open) {
      return undefined;
    }
    const onOtherOpen = (event: Event) => {
      if ((event as CustomEvent<string>).detail !== panelId) {
        setOpen(false);
      }
    };
    const onClick = (event: MouseEvent) => {
      const target = event.target as Element | null;
      if (!wrapper.current || !target || !wrapper.current.contains(target)) {
        setOpen(false);
      } else if (target.closest(".menu-item")) {
        setOpen(false);
      }
    };
    const onKey = (event: KeyboardEvent) => {
      if (event.key === "Escape" && !event.defaultPrevented) {
        event.preventDefault();
        setOpen(false);
        toggle.current?.focus();
      }
    };
    document.addEventListener(MENU_OPEN_EVENT, onOtherOpen);
    document.addEventListener("click", onClick);
    document.addEventListener("keydown", onKey);
    return () => {
      document.removeEventListener(MENU_OPEN_EVENT, onOtherOpen);
      document.removeEventListener("click", onClick);
      document.removeEventListener("keydown", onKey);
    };
  }, [open, panelId]);

  const onToggle = () => {
    const next = !open;
    if (next) {
      document.dispatchEvent(new CustomEvent(MENU_OPEN_EVENT, { detail: panelId }));
    }
    setOpen(next);
  };

  return (
    <div className={className} ref={wrapper} data-menu="">
      <button
        ref={toggle}
        type="button"
        className={buttonClassName}
        aria-expanded={open}
        aria-controls={panelId}
        aria-label={buttonLabel}
        onClick={onToggle}
      >
        {button}
      </button>
      <div id={panelId} className={`menu-panel${panelClassName ? ` ${panelClassName}` : ""}`} hidden={!open}>
        {typeof children === "function" ? children(close) : children}
      </div>
    </div>
  );
}
