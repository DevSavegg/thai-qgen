import { createContext, useCallback, useContext, useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { useT } from "../i18n";
import { Icon } from "./Icon";

/** How long a toast stays, in ms (it waits while hovered or focused). */
export const TOAST_MS = 6000;

/** Toasts shown at once; the oldest goes first. */
export const MAX_TOASTS = 3;

/** A button inside a toast, such as Undo. */
export interface ToastAction {
  label: string;
  run: () => void;
}

interface ToastEntry {
  id: number;
  message: string;
  action?: ToastAction;
}

/** Shows a toast; returns its id. */
export type ShowToast = (message: string, action?: ToastAction) => number;

interface ToastApi {
  toast: ShowToast;
  dismiss: (id: number) => void;
}

const ToastContext = createContext<ToastApi | null>(null);

/**
 * Holds the toast stack and renders the region after the page (a polite live region, so screen
 * readers announce each message).
 *
 * @param props.children the app
 * @return the provider and the region
 */
export function ToastProvider({ children }: { children: ReactNode }) {
  const [entries, setEntries] = useState<ToastEntry[]>([]);
  const next = useRef(1);

  const dismiss = useCallback((id: number) => {
    setEntries((list) => list.filter((entry) => entry.id !== id));
  }, []);

  const toast = useCallback<ShowToast>((message, action) => {
    const id = next.current;
    next.current += 1;
    setEntries((list) => [...list, { id, message, action }].slice(-MAX_TOASTS));
    return id;
  }, []);

  const api = useMemo(() => ({ toast, dismiss }), [toast, dismiss]);

  return (
    <ToastContext.Provider value={api}>
      {children}
      <div id="toasts" className="toasts" role="status" aria-live="polite">
        {entries.map((entry) => (
          <Toast key={entry.id} entry={entry} onDismiss={dismiss} />
        ))}
      </div>
    </ToastContext.Provider>
  );
}

/**
 * One toast: a message, an optional action, and Dismiss. Its timer pauses while the pointer is
 * over it or focus is inside it. When it leaves while holding focus, focus goes to #main.
 *
 * @param props.entry the toast
 * @param props.onDismiss removes it
 * @return the toast
 */
function Toast({ entry, onDismiss }: { entry: ToastEntry; onDismiss: (id: number) => void }) {
  const t = useT().common.toast;
  const box = useRef<HTMLDivElement>(null);
  const timer = useRef<number | undefined>(undefined);

  const close = useCallback(() => {
    const hadFocus = box.current?.contains(document.activeElement) ?? false;
    onDismiss(entry.id);
    if (hadFocus) {
      document.getElementById("main")?.focus();
    }
  }, [entry.id, onDismiss]);

  const arm = useCallback(() => {
    window.clearTimeout(timer.current);
    timer.current = window.setTimeout(close, TOAST_MS);
  }, [close]);
  const hold = useCallback(() => window.clearTimeout(timer.current), []);

  useEffect(() => {
    arm();
    return () => window.clearTimeout(timer.current);
  }, [arm]);

  useEffect(() => {
    const node = box.current;
    return () => {
      // Removed by the stack limit while focused: keep focus somewhere sensible.
      if (node && node.contains(document.activeElement)) {
        document.getElementById("main")?.focus();
      }
    };
  }, []);

  return (
    <div className="toast" ref={box} onMouseEnter={hold} onMouseLeave={arm} onFocus={hold} onBlur={arm}>
      <p>{entry.message}</p>
      {entry.action ? (
        <button
          type="button"
          className="toast-action"
          onClick={() => {
            close();
            entry.action?.run();
          }}
        >
          {entry.action.label}
        </button>
      ) : null}
      <button type="button" className="icon-button toast-close" aria-label={t.dismiss} onClick={close}>
        <Icon name="close" />
      </button>
    </div>
  );
}

/**
 * @return toast(message, action?) and dismiss(id)
 * @throws Error outside ToastProvider
 */
export function useToast(): ToastApi {
  const value = useContext(ToastContext);
  if (!value) {
    throw new Error("useToast needs a ToastProvider.");
  }
  return value;
}
