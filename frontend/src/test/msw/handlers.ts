import { http, HttpResponse } from "msw";
import type { ProblemCode, SessionState } from "../../api/types";
import { adminUsers, invites, limits, ownerAccount, pendingReset, resets } from "../fixtures/admin";
import { indexTask, jobStatus, recentJobs } from "../fixtures/jobs";
import { owner, sessionFor } from "../fixtures/session";

/**
 * @param status the HTTP status
 * @param code the problem code
 * @param detail the sentence
 * @param field the field at fault, if any
 * @return a problem+json reply as the server sends it
 */
export function problem(status: number, code: ProblemCode, detail: string, field?: string) {
  return HttpResponse.json(
    { type: "about:blank", title: code, status, detail, code, field: field ?? null },
    { status, headers: { "Content-Type": "application/problem+json" } },
  );
}

/** @return a 401 not_signed_in reply */
export function unauthorized() {
  return problem(401, "not_signed_in", "Sign in to continue.");
}

/**
 * @param state the session to answer with
 * @return a handler for GET /api/auth/session
 */
export function sessionIs(state: SessionState) {
  return http.get("*/api/auth/session", () => HttpResponse.json(state));
}

/** Default handlers: the owner is signed in and every shared endpoint answers. */
export const handlers = [
  sessionIs(sessionFor(owner)),
  http.post("*/api/auth/session", () => HttpResponse.json({ user: owner }, { status: 201 })),
  http.delete("*/api/auth/session", () => new HttpResponse(null, { status: 204 })),
  http.get("*/api/auth/setup", () => HttpResponse.json({ valid: true })),
  http.get("*/api/auth/signup", () => HttpResponse.json({ valid: true })),
  http.get("*/api/auth/reset", () => HttpResponse.json({ valid: true, username: "tester-b" })),
  http.get("*/api/account", () => HttpResponse.json(ownerAccount)),
  http.put("*/api/account/password", () => new HttpResponse(null, { status: 204 })),
  http.get("*/api/admin/users", () => HttpResponse.json(adminUsers)),
  http.get("*/api/admin/invites", () => HttpResponse.json(invites)),
  http.get("*/api/admin/password-resets", () => HttpResponse.json(resets)),
  http.get("*/api/admin/limits", () => HttpResponse.json(limits)),
  http.post("*/api/admin/users/:id/password-resets", () => HttpResponse.json(pendingReset, { status: 201 })),
  http.get("*/api/jobs", () => HttpResponse.json(recentJobs)),
  http.get("*/api/jobs/:id", () => HttpResponse.json(jobStatus())),
  http.get("*/api/tasks/:id", () => HttpResponse.json(indexTask)),
];
