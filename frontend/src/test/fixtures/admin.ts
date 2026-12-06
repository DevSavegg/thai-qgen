import type { Account, AdminUserList, InviteList, LimitList, PendingReset, PendingResetList } from "../../api/types";
import { owner, rules, tester } from "./session";

/** The base of links the server makes. */
export const baseUrl = "http://127.0.0.1:8000";

/** The owner's Account page data. */
export const ownerAccount = { user: owner, sessions: 2, privacy_note: null } satisfies Account;

/** A tester's Account page data (with the privacy note). */
export const testerAccount = { user: tester, sessions: 1, privacy_note: rules.privacy_note } satisfies Account;

/** A waiting reset link for the locked tester. */
export const pendingReset = {
  user_id: 3,
  username: "tester-b",
  created_at: "2026-11-20T08:00:00+00:00",
  expires_at: "2026-11-21T08:00:00+00:00",
  link: `${baseUrl}/reset?code=reset-code-b`,
} satisfies PendingReset;

/** People: the owner, an active tester, a locked tester and a disabled tester. */
export const adminUsers = {
  now: "2026-11-20T10:00:00+00:00",
  base_url: baseUrl,
  items: [
    { user: owner, lessons: null, jobs_today: 3, ocr_today: 0, locked_until: null, status: "owner", reset: null },
    { user: tester, lessons: 4, jobs_today: 1, ocr_today: 12, locked_until: null, status: "active", reset: null },
    {
      user: { ...tester, id: 3, username: "tester-b" },
      lessons: 0,
      jobs_today: 0,
      ocr_today: 0,
      locked_until: "2026-11-20T10:15:00+00:00",
      status: "locked",
      reset: pendingReset,
    },
    {
      user: { ...tester, id: 4, username: "tester-c", disabled_at: "2026-11-18T12:00:00+00:00" },
      lessons: 2,
      jobs_today: 0,
      ocr_today: 0,
      locked_until: null,
      status: "disabled",
      reset: null,
    },
  ],
} satisfies AdminUserList;

/** Invites: one of each status. */
export const invites = {
  items: [
    {
      id: 4,
      note: "Second-year group",
      status: "unused",
      created_at: "2026-11-19T09:00:00+00:00",
      expires_at: "2026-11-26T09:00:00+00:00",
      used_at: null,
      used_by: null,
      revoked_at: null,
      link: `${baseUrl}/signup?code=invite-code-4`,
    },
    {
      id: 3,
      note: null,
      status: "used",
      created_at: "2026-11-02T09:00:00+00:00",
      expires_at: "2026-11-09T09:00:00+00:00",
      used_at: "2026-11-03T10:15:00+00:00",
      used_by: "tester-a",
      revoked_at: null,
      link: null,
    },
    {
      id: 2,
      note: "Old link",
      status: "expired",
      created_at: "2026-10-01T09:00:00+00:00",
      expires_at: "2026-10-08T09:00:00+00:00",
      used_at: null,
      used_by: null,
      revoked_at: null,
      link: null,
    },
    {
      id: 1,
      note: null,
      status: "revoked",
      created_at: "2026-10-01T08:00:00+00:00",
      expires_at: "2026-10-08T08:00:00+00:00",
      used_at: null,
      used_by: null,
      revoked_at: "2026-10-02T08:00:00+00:00",
      link: null,
    },
  ],
} satisfies InviteList;

/** Waiting reset links. */
export const resets = { items: [pendingReset] } satisfies PendingResetList;

/** Tester limits. */
export const limits = {
  items: [
    { key: "upload_mb", label: "Upload size, per file", value: 25, display: "25 MB", variable: "QGEN_MAX_UPLOAD_MB" },
    { key: "jobs_per_day", label: "Question sets per day", value: 30, display: "30", variable: "QGEN_JOBS_PER_DAY" },
  ],
} satisfies LimitList;
