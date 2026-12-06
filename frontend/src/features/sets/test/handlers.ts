import { http, HttpResponse, type JsonBodyType } from "msw";
import type { SetView } from "../../../api/types";
import { server } from "../../../test/msw/server";
import { meta } from "./fixtures";

/** One request the mock API received. */
export interface Logged {
  method: string;
  path: string;
  body: unknown;
}

/** The mock set API: its current view and every request that changed something. */
export interface SetApi {
  view: SetView;
  log: Logged[];
}

/**
 * @param request a request
 * @return its JSON body, or null when it has none
 */
async function jsonOf(request: Request): Promise<unknown> {
  const text = await request.clone().text();
  return text ? (JSON.parse(text) as unknown) : null;
}

/**
 * Serves meta, the set view and the job status of one set from a mutable store, so a test
 * can change the view a later fetch returns.
 *
 * @param view the view to start with
 * @return the store
 */
export function serveSet(view: SetView): SetApi {
  const store: SetApi = { view, log: [] };
  server.use(
    http.get("*/api/meta", () => HttpResponse.json(meta)),
    http.get("*/api/jobs/:id/view", () => HttpResponse.json(store.view)),
    http.get("*/api/jobs/:id", () => HttpResponse.json(store.view.job)),
  );
  return store;
}

/** HTTP methods a recorded handler can answer. */
type Method = "post" | "put" | "patch" | "delete";

/**
 * Answers one changing request and records it in the store's log.
 *
 * @param store the mock set API
 * @param method the HTTP method
 * @param path the path pattern, e.g. "/api/items/:id/keep"
 * @param reply the body to answer with, or a function that builds the response
 * @param status the status of a plain body reply
 */
export function answer(
  store: SetApi,
  method: Method,
  path: string,
  reply: JsonBodyType | ((body: unknown) => Response | Promise<Response>),
  status = 200,
): void {
  server.use(
    http[method](`*${path}`, async ({ request }) => {
      const body = await jsonOf(request);
      store.log.push({ method: request.method, path: new URL(request.url).pathname, body });
      return typeof reply === "function" ? reply(body) : HttpResponse.json(reply, { status });
    }),
  );
}
