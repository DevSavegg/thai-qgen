import Dialog from "@mui/material/Dialog";
import { createContext, useCallback, useContext, useId, useMemo, useRef, useState, type ReactNode } from "react";
import { useT } from "../i18n";

/** Options for one confirmation. */
export interface ConfirmOptions {
  /** The words on the confirming button (default "OK"). */
  confirmLabel?: string;
  /** True when the action destroys something (the button is not the default one). */
  danger?: boolean;
}

/** Asks a question; resolves true when the person confirms. */
export type Confirm = (message: string, options?: ConfirmOptions) => Promise<boolean>;

const ConfirmContext = createContext<Confirm | null>(null);

interface Pending {
  message: string;
  options: ConfirmOptions;
  resolve: (ok: boolean) => void;
}

/**
 * An accessible confirmation dialog (MUI Dialog: focus trapped inside, Escape cancels, focus
 * returns to the button that asked) that replaces the browser's confirm().
 *
 * @param props.children the app
 * @return the provider and the dialog
 */
export function ConfirmProvider({ children }: { children: ReactNode }) {
  const t = useT().common.dialog;
  const [pending, setPending] = useState<Pending | null>(null);
  const titleId = useId();
  const current = useRef<Pending | null>(null);

  const confirm = useCallback<Confirm>(
    (message, options = {}) =>
      new Promise<boolean>((resolve) => {
        current.current?.resolve(false);
        const next = { message, options, resolve };
        current.current = next;
        setPending(next);
      }),
    [],
  );

  const settle = (ok: boolean) => {
    current.current?.resolve(ok);
    current.current = null;
    setPending(null);
  };

  const value = useMemo(() => confirm, [confirm]);

  return (
    <ConfirmContext.Provider value={value}>
      {children}
      <Dialog
        open={pending !== null}
        onClose={() => settle(false)}
        aria-labelledby={titleId}
        slotProps={{ paper: { className: "confirm-dialog" } }}
      >
        <div className="px-6 pt-5 pb-4">
          <p id={titleId} className="m-0 text-base">
            {pending?.message}
          </p>
          <div className="mt-5 flex flex-wrap justify-end gap-2">
            <button type="button" className="button quiet" onClick={() => settle(false)} autoFocus={pending?.options.danger}>
              {t.cancel}
            </button>
            <button
              type="button"
              className="button primary"
              onClick={() => settle(true)}
              autoFocus={!pending?.options.danger}
            >
              {pending?.options.confirmLabel ?? t.confirm}
            </button>
          </div>
        </div>
      </Dialog>
    </ConfirmContext.Provider>
  );
}

/**
 * @return confirm(message, options) that resolves true when the person confirms
 * @throws Error outside ConfirmProvider
 */
export function useConfirm(): Confirm {
  const value = useContext(ConfirmContext);
  if (!value) {
    throw new Error("useConfirm needs a ConfirmProvider.");
  }
  return value;
}
