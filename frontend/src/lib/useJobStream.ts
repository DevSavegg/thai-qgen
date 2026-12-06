import { useQuery, useQueryClient, type QueryClient } from "@tanstack/react-query";
import { useCallback, useEffect, useRef, useState } from "react";
import { api } from "../api/client";
import { keys } from "../api/keys";
import { jobQuery } from "../api/queries";
import type { JobStatus } from "../api/types";
import { usePoll } from "./usePoll";

/** Stream errors before any message after which the hook polls instead. */
export const STREAM_ERRORS_BEFORE_POLL = 3;
/** Set view refreshes are batched over this long (ms). */
export const SET_VIEW_DEBOUNCE_MS = 300;

/** How the hook follows the job right now. */
export type LiveMode = "sse" | "poll" | "idle";

/**
 * @param job a job status
 * @return true while it can still change: queued, running, or a reroll is running
 */
export function isLive(job: JobStatus): boolean {
  return job.status === "queued" || job.status === "running" || Boolean(job.reroll?.running);
}

/**
 * @param job a job status
 * @return the parts whose change means the set view must be fetched again
 */
export function viewSignature(job: JobStatus): string {
  return JSON.stringify([
    job.status,
    job.items,
    job.passed,
    job.tasks.map((task) => task.id),
    job.reroll ? [job.reroll.running, job.reroll.try, job.reroll.failing, job.reroll.passed, job.reroll.busy] : null,
  ]);
}

/**
 * @param client the query client
 * @param id the set id
 * @return the job fetched now, written to the cache
 */
async function fetchJob(client: QueryClient, id: number): Promise<JobStatus> {
  const { data } = await api.GET("/api/jobs/{job_id}", { params: { path: { job_id: id } } });
  const job = data as JobStatus;
  client.setQueryData(keys.job(id), job);
  return job;
}

/**
 * Follows one question set live. While the tab is visible and the set is
 * queued, running or rerolling, it listens to GET /api/jobs/{id}/events and writes each
 * message to ['job', id]. When the status, counts, active tasks or reroll change, it refreshes
 * the set view (batched over 300 ms) and the set lists. It closes on a terminal status with no
 * reroll running, and on `gone` (the set was deleted). A hidden tab closes the stream; when the
 * tab is shown again the job is fetched once and the stream reopens if it is still live. When
 * the stream fails 3 times before any message (or EventSource is missing) it polls instead.
 * A stream error also asks for the session again, so a signed-out browser goes to sign in.
 *
 * @param jobId the set id
 * @return the job (undefined while loading) and how it is followed
 */
export function useJobStream(jobId: number): { job: JobStatus | undefined; mode: LiveMode } {
  const client = useQueryClient();
  const query = useQuery(jobQuery(jobId));
  const job = query.data;
  const [visible, setVisible] = useState(() => !document.hidden);
  const [failed, setFailed] = useState(false);
  const [refreshing, setRefreshing] = useState(false);
  const last = useRef<string | null>(job ? viewSignature(job) : null);
  const viewTimer = useRef<number | undefined>(undefined);
  const fallback = failed || typeof window.EventSource !== "function";

  const live = job ? isLive(job) : false;

  /** Writes a fresh status and refreshes what depends on it. */
  const apply = useCallback(
    (next: JobStatus) => {
      client.setQueryData(keys.job(jobId), next);
      const signature = viewSignature(next);
      if (last.current !== null && signature !== last.current) {
        window.clearTimeout(viewTimer.current);
        viewTimer.current = window.setTimeout(() => {
          void client.invalidateQueries({ queryKey: keys.setViews(jobId) });
        }, SET_VIEW_DEBOUNCE_MS);
        void client.invalidateQueries({ queryKey: keys.jobsAll() });
        if (!isLive(next)) {
          void client.invalidateQueries({ queryKey: keys.inspector(jobId) });
        }
      }
      last.current = signature;
    },
    [client, jobId],
  );

  useEffect(() => () => window.clearTimeout(viewTimer.current), []);

  useEffect(() => {
    if (job && last.current === null) {
      last.current = viewSignature(job);
    }
  }, [job]);

  // Hidden: the stream closes. Shown again: fetch the job once, then reopen if still live.
  useEffect(() => {
    const onVisibility = () => {
      if (document.hidden) {
        setVisible(false);
        return;
      }
      setRefreshing(true);
      setVisible(true);
      fetchJob(client, jobId)
        .then(apply, () => undefined)
        .finally(() => setRefreshing(false));
    };
    document.addEventListener("visibilitychange", onVisibility);
    return () => document.removeEventListener("visibilitychange", onVisibility);
  }, [client, jobId, apply]);

  const streaming = live && visible && !refreshing && !fallback;

  useEffect(() => {
    if (!streaming) {
      return undefined;
    }
    const source = new EventSource(`/api/jobs/${jobId}/events`);
    let heard = false;
    let errors = 0;
    const close = () => source.close();

    source.onmessage = (event: MessageEvent<string>) => {
      heard = true;
      let next: JobStatus;
      try {
        next = JSON.parse(event.data) as JobStatus;
      } catch {
        return;
      }
      apply(next);
      if (!isLive(next)) {
        close();
      }
    };
    source.addEventListener("gone", () => {
      close();
      void client.invalidateQueries({ queryKey: keys.job(jobId) });
      void client.invalidateQueries({ queryKey: keys.setViews(jobId) });
      void client.invalidateQueries({ queryKey: keys.jobsAll() });
    });
    source.onerror = () => {
      void client.refetchQueries({ queryKey: keys.session() });
      if (!heard) {
        errors += 1;
        if (errors >= STREAM_ERRORS_BEFORE_POLL) {
          close();
          setFailed(true);
        }
      } else if (source.readyState === EventSource.CLOSED) {
        setFailed(true);
      }
    };
    window.addEventListener("pagehide", close);
    return () => {
      window.removeEventListener("pagehide", close);
      close();
    };
  }, [streaming, jobId, client, apply]);

  usePoll(
    async () => {
      const next = await fetchJob(client, jobId);
      apply(next);
      return isLive(next);
    },
    { active: fallback && live && visible, restartKey: jobId },
  );

  const mode: LiveMode = !live || !visible ? "idle" : fallback ? "poll" : "sse";
  return { job, mode };
}
