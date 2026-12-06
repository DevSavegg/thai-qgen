import { useId, useState, type ReactNode } from "react";
import { Icon } from "./Icon";

/**
 * A real button with aria-expanded that shows and hides its panel.
 *
 * @param props.label the toggle's words
 * @param props.children the panel content
 * @param props.defaultOpen open at first (uncontrolled)
 * @param props.open open state (controlled)
 * @param props.onToggle called with the new state (controlled)
 * @param props.className variant class on the wrapper, e.g. "more-settings"
 * @param props.lang the label's language when it is lesson text
 * @return the disclosure
 */
export function Disclosure({
  label,
  children,
  defaultOpen = false,
  open,
  onToggle,
  className,
  lang,
}: {
  label: ReactNode;
  children: ReactNode;
  defaultOpen?: boolean;
  open?: boolean;
  onToggle?: (open: boolean) => void;
  className?: string;
  lang?: string | null;
}) {
  const panelId = useId();
  const [ownOpen, setOwnOpen] = useState(defaultOpen);
  const isOpen = open ?? ownOpen;
  const toggle = () => {
    const next = !isOpen;
    if (open === undefined) {
      setOwnOpen(next);
    }
    onToggle?.(next);
  };
  return (
    <div className={`disclosure${className ? ` ${className}` : ""}`}>
      <button type="button" className="disclosure-toggle" aria-expanded={isOpen} aria-controls={panelId} onClick={toggle}>
        <Icon name="chevron" />
        <span className="disclosure-label" lang={lang ?? undefined}>
          {label}
        </span>
      </button>
      <div id={panelId} className="disclosure-panel" hidden={!isOpen}>
        {children}
      </div>
    </div>
  );
}
