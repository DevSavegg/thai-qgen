import { useEffect, useState } from "react";
import { Link, useNavigate } from "react-router";
import { api } from "../../../api/client";
import { errorText } from "../../../api/errors";
import type { JobStatus, SetView } from "../../../api/types";
import { Icon } from "../../../components/Icon";
import { Notice } from "../../../components/Notice";
import { ProgressBar } from "../../../components/ProgressBar";
import { useToast } from "../../../components/Toasts";
import { useT } from "../../../i18n";
import { duration } from "../../../lib/format";

/**
 * @param since an ISO time, or null before the set started
 * @return seconds since then, ticking once a second, or null
 */
function useElapsed(since: string | null): number | null {
  const [now, setNow] = useState(() => Date.now());
  useEffect(() => {
    if (!since) {
      return undefined;
    }
    const timer = window.setInterval(() => setNow(Date.now()), 1000);
    return () => window.clearInterval(timer);
  }, [since]);
  if (!since) {
    return null;
  }
  return Math.max(0, (now - Date.parse(since)) / 1000);
}

/**
 * The progress panel of a queued or running set. Percent and stage come from the
 * live job status when there is one, else from the set view.
 *
 * @param props.view the set view
 * @param props.job the live job status, or undefined
 * @return the panel
 */
export function ProgressPanel({ view, job }: { view: SetView; job: JobStatus | undefined }) {
  const t = useT().sets.progress;
  const live = job ?? view.job;
  const queued = live.status === "queued";
  const percent = Math.round((live.progress ?? 0) * 100);
  const busy = live.busy_text ?? view.progress?.busy_text ?? null;
  const stage = queued
    ? busy
      ? t.waitingBusy(busy)
      : t.waiting
    : (live.stage_text ?? view.progress?.stage ?? (live.message || t.working));
  const elapsed = useElapsed(live.started_at ?? view.progress?.started_at ?? null);
  return (
    <section className="progress-panel" aria-labelledby="progress-title">
      <div className="progress-top">
        <h2 className="small-title" id="progress-title">
          {t.title}
        </h2>
        <span className="progress-percent">{percent}%</span>
      </div>
      <ProgressBar value={live.progress ?? 0} label={t.label} />
      <p className="progress-stage" aria-live="polite">
        {stage}
      </p>
      <p className="field-hint">
        <span>{elapsed !== null && !queued ? t.runningFor(duration(elapsed)) : ""}</span>
        {t.leave}
      </p>
    </section>
  );
}

/**
 * "Try again with the same settings": posts the composer values rebuilt from the set's
 * request and opens the new set.
 *
 * @param props.retry the values, from the set view
 * @return the button
 */
export function RetryButton({ retry }: { retry: NonNullable<SetView["retry"]> }) {
  const t = useT().sets;
  const network = useT().common.errors.network;
  const navigate = useNavigate();
  const { toast } = useToast();
  const [working, setWorking] = useState(false);
  const run = async () => {
    setWorking(true);
    try {
      const { data } = await api.POST("/api/jobs", { body: retry });
      if (data) {
        void navigate(`/jobs/${data.job_id}`);
      }
    } catch (error) {
      toast(t.toasts.failedAction(errorText(error, network)));
    } finally {
      setWorking(false);
    }
  };
  return (
    <button type="button" className="button" disabled={working} onClick={() => void run()}>
      <Icon name="refresh" />
      <span>{t.failed.retry}</span>
    </button>
  );
}

/**
 * The failed set's notice with the retry button when the preset is still offered.
 *
 * @param props.view the set view
 * @return the notice
 */
export function FailedPanel({ view }: { view: SetView }) {
  const t = useT().sets.failed;
  return (
    <Notice kind="error">
      <p>
        <strong>{t.stopped}</strong> {view.job.error ? `${view.job.error} ` : ""}
        <Link to={`/jobs/${view.job.id}/inspector`}>{t.link}</Link>
        {t.tail}
      </p>
      {view.retry ? (
        <div className="retry">
          <RetryButton retry={view.retry} />
        </div>
      ) : null}
    </Notice>
  );
}
