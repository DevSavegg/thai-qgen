import { useEffect, useRef } from "react";
import type { Reroll } from "../../../api/types";
import { Icon } from "../../../components/Icon";
import { Spinner } from "../../../components/Spinner";
import { useToast } from "../../../components/Toasts";
import { useT } from "../../../i18n";

/**
 * Says when a reroll that was running ends: "Reroll finished: …" or "Reroll stopped: …".
 *
 * @param reroll the live reroll state, or null
 */
export function useRerollEndToast(reroll: Reroll | null | undefined): void {
  const t = useT().sets.toasts;
  const { toast } = useToast();
  const wasRunning = useRef(false);
  useEffect(() => {
    const running = Boolean(reroll?.running);
    if (wasRunning.current && !running && reroll) {
      toast(
        reroll.stopped
          ? t.rerollStopped(reroll.passed, reroll.targets)
          : t.rerollFinished(reroll.passed, reroll.targets),
      );
    }
    wasRunning.current = running;
  }, [reroll, toast, t]);
}

/**
 * The reroll panel while a reroll runs: try count, how many still fail, the cap,
 * and Stop (gone once stopping).
 *
 * @param props.reroll the live reroll state
 * @param props.stopping true while the stop request is on its way
 * @param props.onStop asks the server to stop
 * @return the panel
 */
export function RerollPanel({ reroll, stopping, onStop }: { reroll: Reroll; stopping: boolean; onStop: () => void }) {
  const t = useT().sets.reroll;
  return (
    <section className="reroll-panel" aria-label={t.label} data-region="reroll">
      <Spinner />
      <p className="reroll-text">
        <span role="status" aria-live="polite">
          {reroll.stopped ? t.stopping : t.running(reroll.try, reroll.failing, reroll.targets)}
        </span>
        <span className="muted">{t.cap(reroll.cap)}</span>
      </p>
      {reroll.stopped ? null : (
        <button type="button" className="button" disabled={stopping} onClick={onStop}>
          <Icon name="close" />
          <span>{t.stop}</span>
        </button>
      )}
    </section>
  );
}
