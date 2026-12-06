import { useRef } from "react";
import { useT } from "../i18n";
import { Icon } from "./Icon";
import { useToast } from "./Toasts";

/**
 * A link to pass on by hand (invite, reset, practice): a read-only field that selects itself
 * and a Copy link button. Copying uses the Clipboard API on secure origins, else selects the
 * text and asks the browser to copy; when neither works a toast says to press Ctrl+C.
 *
 * @param props.value the link
 * @param props.label what it is, for screen readers (e.g. "The new invite link")
 * @return the field and the button
 */
export function CopyField({ value, label }: { value: string; label: string }) {
  const t = useT().common.copy;
  const { toast } = useToast();
  const field = useRef<HTMLInputElement>(null);

  const byHand = () => {
    const input = field.current;
    if (!input) {
      return;
    }
    input.focus();
    input.select();
    let ok = false;
    try {
      ok = document.execCommand("copy");
    } catch {
      ok = false;
    }
    toast(ok ? t.copied : t.byHand);
  };

  const copy = () => {
    if (navigator.clipboard && window.isSecureContext) {
      navigator.clipboard.writeText(value).then(() => toast(t.copied), byHand);
    } else {
      byHand();
    }
  };

  return (
    <div className="copy-field">
      <input
        ref={field}
        type="text"
        className="copy-input"
        value={value}
        readOnly
        aria-label={label}
        spellCheck={false}
        onFocus={(event) => event.currentTarget.select()}
      />
      <button type="button" className="button" onClick={copy}>
        <Icon name="copy" />
        <span>{t.button}</span>
      </button>
    </div>
  );
}
