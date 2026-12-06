import { useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { Link } from "react-router";
import { api } from "../../../api/client";
import { errorText } from "../../../api/errors";
import type { Share } from "../../../api/types";
import { useConfirm } from "../../../components/ConfirmDialog";
import { CopyField } from "../../../components/CopyField";
import { useToast } from "../../../components/Toasts";
import { useT } from "../../../i18n";
import { body, writeShare } from "../api";

/**
 * @param share the share state
 * @return the full practice address: the server's, or this origin's when it sent none
 */
function linkOf(share: Share): string {
  if (share.url) {
    return share.url.startsWith("/") ? `${window.location.origin}${share.url}` : share.url;
  }
  return `${window.location.origin}/p/${share.token ?? ""}`;
}

/**
 * The practice link panel of a finished set: make a link, copy it, stop it, and
 * preview what students see. Hidden unless the set is done and has questions.
 *
 * @param props.jobId the set id
 * @param props.share the share state from the set view
 * @return the panel, or nothing
 */
export function PracticeSharePanel({ jobId, share }: { jobId: number; share: Share }) {
  const t = useT().sets.share;
  const failed = useT().sets.toasts.failedAction;
  const network = useT().common.errors.network;
  const client = useQueryClient();
  const confirm = useConfirm();
  const { toast } = useToast();
  const [working, setWorking] = useState(false);

  if (!share.available) {
    return null;
  }

  const shown = (
    <>
      {t.shown(share.n_questions)}
      {share.n_review ? t.shownReview(share.n_review) : ""}
      {t.shownTail}
    </>
  );

  const run = async (request: () => Promise<Share>) => {
    setWorking(true);
    try {
      writeShare(client, jobId, await request());
    } catch (error) {
      toast(failed(errorText(error, network)));
    } finally {
      setWorking(false);
    }
  };

  const make = () =>
    void run(async () => body((await api.PUT("/api/jobs/{job_id}/share", { params: { path: { job_id: jobId } } })).data));

  const stop = async () => {
    if (!(await confirm(t.stopConfirm, { confirmLabel: t.stop, danger: true }))) {
      return;
    }
    await run(async () =>
      body((await api.DELETE("/api/jobs/{job_id}/share", { params: { path: { job_id: jobId } } })).data),
    );
  };

  const preview = (
    <Link className="button quiet" to={`/jobs/${jobId}/practice`}>
      {t.preview}
    </Link>
  );

  return (
    <section className="panel practice-share" id="practice" tabIndex={-1} aria-labelledby="practice-title">
      <h2 className="small-title" id="practice-title">
        {t.title}
      </h2>
      {share.token ? (
        <>
          <CopyField value={linkOf(share)} label={t.linkLabel} />
          <p className="field-hint">
            {t.anyone}
            {shown}
          </p>
          <div className="row-actions">
            <button type="button" className="button quiet" disabled={working} onClick={() => void stop()}>
              {t.stop}
            </button>
            {preview}
          </div>
        </>
      ) : (
        <>
          <p>{t.none}</p>
          <p className="field-hint">{shown}</p>
          <div className="row-actions">
            <button type="button" className="button" disabled={working} onClick={make}>
              {t.make}
            </button>
            {preview}
          </div>
        </>
      )}
    </section>
  );
}
