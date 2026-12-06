/**
 * The `next` rule for redirects after sign-in, the same as the server's: only a path on this
 * site is followed. Absolute URLs, "//host" and "/\host" (which browsers read as another host),
 * backslashes, control characters and the sign-in pages themselves are refused.
 */

/** Longest `next` value followed. */
export const MAX_NEXT_LENGTH = 2000;

/** Paths that never make sense after signing in. */
const REFUSED_PATHS = new Set(["/login", "/signup", "/setup", "/reset", "/logout"]);

/**
 * @param value a `next` parameter from a link
 * @return it when it is a path on this site ("/jobs/3?show=all"), else null
 */
export function safeNext(value: string | null | undefined): string | null {
  if (!value || value.length > MAX_NEXT_LENGTH) {
    return null;
  }
  if (!value.startsWith("/") || value.startsWith("//")) {
    return null;
  }
  for (const ch of value) {
    const code = ch.charCodeAt(0);
    if (ch === "\\" || code < 32 || code === 127) {
      return null;
    }
  }
  const path = value.split(/[?#]/, 1)[0];
  if (REFUSED_PATHS.has(path)) {
    return null;
  }
  return value;
}

/**
 * @param location the current path and query, e.g. "/jobs/3?show=failed"
 * @return the sign-in URL that comes back to it, e.g. "/login?next=%2Fjobs%2F3%3Fshow%3Dfailed"
 */
export function loginUrl(location: string): string {
  const next = safeNext(location);
  return next ? `/login?next=${encodeURIComponent(next)}` : "/login";
}
