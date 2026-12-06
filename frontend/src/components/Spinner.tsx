/**
 * @param props.label words for assistive technology; omit when text next to it says the same
 * @return a small busy spinner
 */
export function Spinner({ label }: { label?: string }) {
  return label ? <span className="spinner" role="img" aria-label={label} /> : <span className="spinner" aria-hidden="true" />;
}
