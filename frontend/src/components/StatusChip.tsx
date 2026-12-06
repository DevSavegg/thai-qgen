import type { JobState } from "../api/types";
import { useT } from "../i18n";
import { share } from "../lib/format";
import { Chip } from "./Chip";

/**
 * A question set's status as a chip: Waiting, Running (with its share in lists), Done, Failed.
 *
 * @param props.status the set's status
 * @param props.progress 0 to 1; shown after "Running" when withProgress is set
 * @param props.withProgress true in lists ("Running 40%"); the set page head leaves it out
 * @return the chip
 */
export function StatusChip({
  status,
  progress,
  withProgress = false,
}: {
  status: JobState;
  progress?: number | null;
  withProgress?: boolean;
}) {
  const t = useT().common.status;
  switch (status) {
    case "queued":
      return <Chip tone="busy">{t.queued}</Chip>;
    case "running":
      return <Chip tone="busy">{withProgress ? t.runningShare(share(progress ?? 0)) : t.running}</Chip>;
    case "done":
      return <Chip tone="ok">{t.done}</Chip>;
    default:
      return <Chip tone="bad">{t.failed}</Chip>;
  }
}
