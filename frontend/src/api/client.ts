import createClient, { type Middleware } from "openapi-fetch";
import { common } from "../i18n/en/common";
import { loginUrl } from "../lib/safeNext";
import { problemFrom } from "./errors";
import type { paths } from "./types";

/** Called once when any API reply says the session is gone (401). */
export type SignedOutHandler = () => void;

/**
 * The default reaction to a 401 before the app installs its own: a full navigation to the
 * sign-in page, which comes back here afterwards.
 */
function defaultSignedOut(): void {
  window.location.assign(loginUrl(window.location.pathname + window.location.search));
}

let signedOutHandler: SignedOutHandler = defaultSignedOut;

/**
 * Installs the app's 401 handler (clear the query cache, route to /login?next=).
 *
 * @param handler the handler, or null to restore the default
 */
export function setSignedOutHandler(handler: SignedOutHandler | null): void {
  signedOutHandler = handler ?? defaultSignedOut;
}

/** @return a promise that never settles: the caller waits while the browser leaves the page */
function never<T>(): Promise<T> {
  return new Promise<T>(() => undefined);
}

/**
 * One middleware for every call: asks for JSON, hands a 401 to the signed-out handler (the
 * call then never resolves), and turns any other non-2xx reply into a thrown ApiError.
 * openapi-fetch already sends JSON bodies as application/json, which the server requires.
 */
const middleware: Middleware = {
  onRequest({ request }) {
    if (!request.headers.has("Accept")) {
      request.headers.set("Accept", "application/json");
    }
    return request;
  },
  async onResponse({ response }) {
    if (response.status === 401) {
      signedOutHandler();
      return never<Response>();
    }
    if (!response.ok) {
      throw await problemFrom(response, common.errors.unexpected(response.status));
    }
    return undefined;
  },
};

/**
 * The typed API client. Paths and bodies come from the OpenAPI contract, so a call that does
 * not match it fails the type check. Same origin, cookie session; fetch is looked up per call
 * so test interceptors that replace it are honoured.
 */
export const api = createClient<paths>({
  baseUrl: typeof window !== "undefined" ? window.location.origin : "",
  credentials: "same-origin",
  fetch: (input: Request) => globalThis.fetch(input),
});
api.use(middleware);
