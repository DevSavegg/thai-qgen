import type { ShowFilter, TaskKind } from "./types";

/** Filter for the task list query. */
export interface TaskFilter {
  active?: boolean;
  kind?: TaskKind;
  job_id?: number;
}

/** Parameters of the set list query. */
export interface JobListParams {
  limit?: number;
}

/**
 * Query keys for every cached API document, in one place so invalidation reads the same
 * everywhere. Each key starts with the resource name, so a prefix invalidates every variant
 * (for example `keys.setViews(5)` matches each filter of set 5).
 */
export const keys = {
  session: () => ["session"] as const,
  meta: () => ["meta"] as const,
  howItWorks: () => ["howItWorks"] as const,
  lessons: () => ["lessons"] as const,
  lesson: (id: string) => ["lesson", id] as const,
  jobsAll: () => ["jobs"] as const,
  jobs: (params: JobListParams = {}) => ["jobs", params] as const,
  job: (id: number) => ["job", id] as const,
  setViews: (id: number) => ["setView", id] as const,
  setView: (id: number, show: ShowFilter) => ["setView", id, show] as const,
  item: (id: number) => ["item", id] as const,
  scenario: (id: number) => ["scenario", id] as const,
  inspector: (id: number) => ["inspector", id] as const,
  share: (id: number) => ["share", id] as const,
  task: (id: number) => ["task", id] as const,
  tasks: (filter: TaskFilter = {}) => ["tasks", filter] as const,
  account: () => ["account"] as const,
  adminUsers: () => ["admin", "users"] as const,
  adminInvites: () => ["admin", "invites"] as const,
  adminResets: () => ["admin", "resets"] as const,
  adminLimits: () => ["admin", "limits"] as const,
  practice: (token: string) => ["practice", token] as const,
  practicePreview: (id: number) => ["practicePreview", id] as const,
};
