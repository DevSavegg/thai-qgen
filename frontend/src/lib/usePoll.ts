import { useEffect, useRef } from "react";

/** Wait before the first step (ms). */
export const POLL_FIRST_MS = 1500;
/** Each later wait grows by this factor. */
export const POLL_GROWTH = 1.35;
/** Longest wait between steps (ms). */
export const POLL_MAX_MS = 5000;

/**
 * What a step reports: false stops polling, "changed" polls on with the wait reset to the
 * first one, anything else polls on with a longer wait.
 */
export type PollResult = boolean | "changed" | void;

/** Options of usePoll. */
export interface PollOptions {
  /** Poll only while true (default true). */
  active?: boolean;
  /** Polling starts over (first wait again) when this changes, even after a stop. */
  restartKey?: string | number;
}

/**
 * @param wait the last wait (ms)
 * @return the next one: x1.35, rounded, at most 5000 ms
 */
export function nextWait(wait: number): number {
  return Math.min(POLL_MAX_MS, Math.round(wait * POLL_GROWTH));
}

/**
 * Polls with back-off: the first step runs after 1500 ms, each later wait is x1.35
 * up to 5000 ms, and one step runs at a time. Nothing runs while the tab is hidden; when it is
 * shown again the step runs at once and the wait starts over. A step that throws is retried
 * later. The app sits behind a request-counting tunnel, so this never polls faster.
 *
 * @param step the work; returns false to stop, "changed" to reset the wait
 * @param options active flag and restart key
 */
export function usePoll(step: () => Promise<PollResult> | PollResult, options: PollOptions = {}): void {
  const { active = true, restartKey } = options;
  const latest = useRef(step);

  useEffect(() => {
    latest.current = step;
  });

  useEffect(() => {
    if (!active) {
      return undefined;
    }
    let timer: number | undefined;
    let wait = POLL_FIRST_MS;
    let running = false;
    let stopped = false;
    let missed = false;

    const schedule = (ms: number) => {
      window.clearTimeout(timer);
      timer = window.setTimeout(run, ms);
    };

    async function run(): Promise<void> {
      timer = undefined;
      if (stopped || running) {
        return;
      }
      if (document.hidden) {
        missed = true;
        return;
      }
      running = true;
      let result: PollResult = true;
      try {
        result = await latest.current();
      } catch {
        result = true;
      }
      running = false;
      if (stopped) {
        return;
      }
      if (result === false) {
        stopped = true;
        return;
      }
      wait = result === "changed" ? POLL_FIRST_MS : nextWait(wait);
      schedule(wait);
    }

    const onVisible = () => {
      if (document.hidden || stopped) {
        return;
      }
      if (missed || timer !== undefined) {
        missed = false;
        wait = POLL_FIRST_MS / POLL_GROWTH;
        window.clearTimeout(timer);
        timer = undefined;
        void run();
      }
    };

    schedule(POLL_FIRST_MS);
    document.addEventListener("visibilitychange", onVisible);
    return () => {
      stopped = true;
      window.clearTimeout(timer);
      document.removeEventListener("visibilitychange", onVisible);
    };
  }, [active, restartKey]);
}
