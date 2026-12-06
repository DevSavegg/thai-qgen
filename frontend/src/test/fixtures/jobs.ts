import type { JobList, JobStatus, Task } from "../../api/types";

/** The sidebar's Recent list: one done set and one running set. */
export const recentJobs = {
  items: [
    {
      id: 12,
      kind: "lesson",
      status: "running",
      progress: 0.4,
      title: "Whole lesson: Photosynthesis (en-photosynthesis)",
      name: "Photosynthesis",
      lang: "en",
      n_items: 0,
      n_passed: 0,
      n_asked: 10,
      setup_name: "Typhoon, full prompt",
      setup: "Typhoon 4B, full prompt; verifier typhoon",
      created_at: "2026-11-20T09:00:00+00:00",
      finished_at: null,
    },
    {
      id: 11,
      kind: "topic",
      status: "done",
      progress: 1,
      title: "Topic: light reactions",
      name: "light reactions",
      lang: "en",
      n_items: 8,
      n_passed: 7,
      n_asked: 8,
      setup_name: "Typhoon, full prompt",
      setup: "Typhoon 4B, full prompt; verifier typhoon",
      created_at: "2026-11-19T09:00:00+00:00",
      finished_at: "2026-11-19T09:04:00+00:00",
    },
  ],
} satisfies JobList;

/** An index task on set 12. */
export const indexTask = {
  id: 7,
  kind: "index",
  target: "en-photosynthesis",
  job_id: 12,
  status: "running",
  message: "Indexing",
  error: null,
  result: null,
  created_at: "2026-11-20T09:00:00+00:00",
  started_at: "2026-11-20T09:00:01+00:00",
  finished_at: null,
  progress: 0.5,
  reroll: false,
  active: true,
} satisfies Task;

/**
 * @param overrides fields to change
 * @return the status of set 12 (running unless overridden)
 */
export function jobStatus(overrides: Partial<JobStatus> = {}): JobStatus {
  return {
    id: 12,
    kind: "lesson",
    status: "running",
    progress: 0.4,
    message: "Writing questions",
    stage_text: "Writing question 4 of 10",
    created_at: "2026-11-20T09:00:00+00:00",
    started_at: "2026-11-20T09:00:02+00:00",
    finished_at: null,
    updated_at: "2026-11-20T09:01:00+00:00",
    error: null,
    request: {},
    setup: "Typhoon 4B, full prompt; verifier typhoon",
    items: 3,
    passed: 2,
    summary: null,
    seconds: null,
    tasks: [],
    worker: null,
    busy_text: null,
    reroll: null,
    ...overrides,
  } satisfies JobStatus;
}
