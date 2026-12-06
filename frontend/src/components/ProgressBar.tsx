/**
 * A native <progress> bar, 8 px tall, accent fill.
 *
 * @param props.value how much is done, 0 to 1, or null while unknown
 * @param props.label what the bar measures (its accessible name)
 * @param props.id the element id
 * @return the bar
 */
export function ProgressBar({ value, label, id }: { value: number | null | undefined; label: string; id?: string }) {
  const clamped = value === null || value === undefined ? undefined : Math.max(0, Math.min(1, value));
  return <progress className="bar" max={1} value={clamped} aria-label={label} id={id} />;
}
