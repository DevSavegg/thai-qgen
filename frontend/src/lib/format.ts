/**
 * Formatters for numbers, durations and times, ported from the server's Python helpers so the
 * same value reads the same everywhere. format.test.ts checks them against cases recorded from
 * the Python originals (src/lib/__fixtures__/format_cases.json).
 *
 * Python's fixed-point formatting rounds a tie half to even on the exact binary value, and so
 * does round(); JavaScript's toFixed and Math.round round ties up. pyFixed and pyRound close that
 * gap.
 */

const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];

/**
 * @param value a finite number
 * @param digits decimals to keep (0-20)
 * @return value formatted like Python's f"{value:.{digits}f}" (ties to even)
 */
export function pyFixed(value: number, digits: number): string {
  // toFixed works on the exact binary value, so a long expansion shows whether the value is an
  // exact tie: the digits after the kept ones are a 5 followed only by zeros.
  const exact = Math.abs(value).toFixed(Math.min(100, digits + 60));
  const dot = exact.indexOf(".");
  const head = exact.slice(0, digits === 0 ? dot : dot + 1 + digits);
  const tail = exact.slice(dot + 1 + digits);
  if (!/^50*$/.test(tail)) {
    return value.toFixed(digits);
  }
  // A tie: toFixed rounds away from zero, Python to the even neighbour. When the truncated
  // digits already end even, Python keeps them; otherwise both round away from zero.
  const last = Number(head.slice(-1));
  if (last % 2 === 0) {
    return (value < 0 ? "-" : "") + head;
  }
  return value.toFixed(digits);
}

/**
 * @param value a finite number
 * @return value rounded like Python's round(): to the nearest integer, ties to even
 */
export function pyRound(value: number): number {
  const floor = Math.floor(value);
  const diff = value - floor;
  if (diff < 0.5) {
    return floor;
  }
  if (diff > 0.5) {
    return floor + 1;
  }
  return floor % 2 === 0 ? floor : floor + 1;
}

/**
 * @param text digits with an optional sign and decimal part
 * @return the integer part grouped in thousands with commas
 */
function groupThousands(text: string): string {
  const negative = text.startsWith("-");
  const body = negative ? text.slice(1) : text;
  const [whole, fraction] = body.split(".");
  const grouped = whole.replace(/\B(?=(\d{3})+(?!\d))/g, ",");
  return (negative ? "-" : "") + grouped + (fraction !== undefined ? `.${fraction}` : "");
}

/**
 * @param value seconds, or null
 * @return them for a table: "0.42 s", "12.3 s", "2 min 05 s", or "-"
 */
export function seconds(value: number | null | undefined): string {
  if (value === null || value === undefined) {
    return "-";
  }
  if (value < 10) {
    return `${pyFixed(value, 2)} s`;
  }
  if (value < 120) {
    return `${pyFixed(value, 1)} s`;
  }
  const total = pyRound(value);
  const minutes = Math.floor(total / 60);
  const rest = total - minutes * 60;
  return `${minutes} min ${String(rest).padStart(2, "0")} s`;
}

/**
 * @param value seconds, or null
 * @return them in words for a sentence: "74 s", "2 min 5 s", "3 min", or "-"
 */
export function duration(value: number | null | undefined): string {
  if (value === null || value === undefined) {
    return "-";
  }
  if (value < 90) {
    return `${pyFixed(value, 0)} s`;
  }
  const total = pyRound(value);
  const minutes = Math.floor(total / 60);
  const rest = total - minutes * 60;
  return rest ? `${minutes} min ${rest} s` : `${minutes} min`;
}

/**
 * @param timestamp an ISO 8601 UTC time as the server sends it, or null
 * @return it to the second, e.g. "2026-11-08 09:19:52 UTC", or "-"
 */
export function when(timestamp: string | null | undefined): string {
  return timestamp ? `${timestamp.slice(0, 19).replace("T", " ")} UTC` : "-";
}

/** A date in words with its full time, for a <time> element. */
export interface DayText {
  /** e.g. "8 Nov 2026", or "-" */
  text: string;
  /** the ISO timestamp for the datetime attribute, or null for "-" */
  iso: string | null;
  /** the full time for the title attribute, e.g. "2026-11-08 09:19:52 UTC", or null */
  title: string | null;
}

/**
 * @param timestamp an ISO 8601 UTC time, or null
 * @return the date in words ("8 Nov 2026", no leading zero) with the full time for a title
 */
export function day(timestamp: string | null | undefined): DayText {
  if (!timestamp || timestamp.length < 10) {
    return { text: "-", iso: null, title: null };
  }
  const year = timestamp.slice(0, 4);
  const month = Number(timestamp.slice(5, 7));
  const date = Number(timestamp.slice(8, 10));
  return { text: `${date} ${MONTHS[month - 1]} ${year}`, iso: timestamp, title: when(timestamp) };
}

/**
 * @param value a number, or null
 * @param digits decimals to show
 * @return it with thousands separators, e.g. "1,234.5", or "-"
 */
export function number(value: number | null | undefined, digits = 0): string {
  if (value === null || value === undefined) {
    return "-";
  }
  return groupThousands(pyFixed(value, digits));
}

/**
 * @param value a share from 0 to 1, or null
 * @return it as a whole percentage, e.g. "40%", or "-"
 */
export function share(value: number | null | undefined): string {
  return value === null || value === undefined ? "-" : `${pyFixed(value * 100, 0)}%`;
}

/**
 * @param timestamp an ISO 8601 time, or null
 * @param timeZone an IANA time zone, or undefined for the browser's own clock
 * @return it on that clock as "{day} {Mon} {HH:MM}", e.g. "8 Nov 14:05", or "-"
 */
export function localTime(timestamp: string | null | undefined, timeZone?: string): string {
  if (!timestamp) {
    return "-";
  }
  const moment = new Date(timestamp);
  if (Number.isNaN(moment.getTime())) {
    return "-";
  }
  const parts = new Intl.DateTimeFormat("en-GB", {
    timeZone,
    day: "numeric",
    month: "numeric",
    hour: "2-digit",
    minute: "2-digit",
    hourCycle: "h23",
  }).formatToParts(moment);
  const part = (type: Intl.DateTimeFormatPartTypes) => parts.find((p) => p.type === type)?.value ?? "";
  return `${Number(part("day"))} ${MONTHS[Number(part("month")) - 1]} ${part("hour")}:${part("minute")}`;
}

/**
 * @param count how many
 * @param word the singular, e.g. "question"
 * @param words the plural, or undefined for word + "s"
 * @return e.g. "1 question", "1,234 questions"
 */
export function plural(count: number, word: string, words?: string | null): string {
  return `${groupThousands(String(count))} ${count === 1 ? word : (words ?? `${word}s`)}`;
}
