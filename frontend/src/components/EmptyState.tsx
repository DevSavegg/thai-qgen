import type { ReactNode } from "react";

/**
 * @param props.title what is missing, in a few words
 * @param props.text the next step
 * @param props.actions buttons for that step
 * @return an empty-state block
 */
export function EmptyState({ title, text, actions }: { title: ReactNode; text?: ReactNode; actions?: ReactNode }) {
  return (
    <div className="empty">
      <p className="empty-title">{title}</p>
      {text ? <p className="empty-text">{text}</p> : null}
      {actions ? <div className="empty-actions">{actions}</div> : null}
    </div>
  );
}
