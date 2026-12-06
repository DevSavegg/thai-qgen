import type { InputHTMLAttributes, ReactNode } from "react";
import { FieldError, FieldHint } from "./FieldHint";

/**
 * A labelled input with an optional hint and the server's message for it, both linked with
 * aria-describedby. Every other prop goes to the input.
 *
 * @param props.id the input's id (unique on the page)
 * @param props.label the label text
 * @param props.hint a hint under the input
 * @param props.error the server's message for this field, or null
 * @return the field
 */
export function FormField({
  id,
  label,
  hint,
  error,
  ...input
}: {
  id: string;
  label: ReactNode;
  hint?: ReactNode;
  error?: string | null;
} & Omit<InputHTMLAttributes<HTMLInputElement>, "id">) {
  const hintId = hint ? `${id}-hint` : undefined;
  const errorId = error ? `${id}-error` : undefined;
  const described = [hintId, errorId].filter(Boolean).join(" ") || undefined;
  return (
    <div className="field">
      <label className="field-label" htmlFor={id}>
        {label}
      </label>
      <input id={id} aria-describedby={described} aria-invalid={error ? true : undefined} {...input} />
      {hint ? <FieldHint id={hintId}>{hint}</FieldHint> : null}
      <FieldError id={errorId}>{error}</FieldError>
    </div>
  );
}
