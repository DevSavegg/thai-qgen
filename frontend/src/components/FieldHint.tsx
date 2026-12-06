import type { ReactNode } from "react";

/**
 * @param props.id the id a field's aria-describedby points at
 * @param props.children the hint
 * @return a muted hint under a field
 */
export function FieldHint({ id, children }: { id?: string; children: ReactNode }) {
  return (
    <p className="field-hint" id={id}>
      {children}
    </p>
  );
}

/**
 * @param props.id the id a field's aria-describedby points at
 * @param props.children the server's message for the field, or nothing
 * @return the message in the error colour next to its field, or nothing
 */
export function FieldError({ id, children }: { id?: string; children?: ReactNode }) {
  if (!children) {
    return null;
  }
  return (
    <p className="field-error" id={id}>
      {children}
    </p>
  );
}
