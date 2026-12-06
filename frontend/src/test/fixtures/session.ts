import type { SessionState, User } from "../../api/types";

/** The rules sentences the server sends with the session. */
export const rules = {
  username: "3 to 32 characters: letters a-z, digits, dot, dash or underscore.",
  password: "At least 10 characters. A few unrelated words make a good one.",
  privacy_note:
    "Lessons you upload are stored on the host's computer. The AI models that read them run on that computer, or on a GPU server the host has set up for this app. Don't upload private or confidential material.",
} satisfies SessionState["rules"];

/** The sign-in lock policy. */
export const lockPolicy = { max_failures: 5, window_minutes: 15, lock_minutes: 15 } satisfies SessionState["lock_policy"];

/** The owner account. */
export const owner = {
  id: 1,
  username: "owner",
  role: "owner",
  is_owner: true,
  created_at: "2026-11-01T08:00:00+00:00",
  last_seen_at: "2026-11-20T09:30:00+00:00",
  disabled_at: null,
} satisfies User;

/** A tester account. */
export const tester = {
  id: 2,
  username: "tester-a",
  role: "tester",
  is_owner: false,
  created_at: "2026-11-03T10:15:00+00:00",
  last_seen_at: "2026-11-19T14:05:00+00:00",
  disabled_at: null,
} satisfies User;

/**
 * @param user who is signed in, or null for a signed-out browser
 * @param setupPending true while no owner exists
 * @return a session state
 */
export function sessionFor(user: User | null, setupPending = false): SessionState {
  return {
    signed_in: user !== null,
    user,
    setup_pending: setupPending,
    max_upload_mb: 25,
    lock_policy: lockPolicy,
    rules,
  } satisfies SessionState;
}
