import { day } from "../lib/format";

/**
 * @param props.value an ISO 8601 UTC time, or null
 * @return the date in words ("8 Nov 2026") in a <time> element with the full time on hover,
 *         or "-"
 */
export function Day({ value }: { value: string | null | undefined }) {
  const parts = day(value);
  if (!parts.iso) {
    return <>{parts.text}</>;
  }
  return (
    <time dateTime={parts.iso} title={parts.title ?? undefined}>
      {parts.text}
    </time>
  );
}
