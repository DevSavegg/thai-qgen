import type { ToneLabel } from "../api/types";
import { Chip } from "./Chip";

/**
 * A question's verdict as a chip, with the words and tone from /api/meta (verdicts).
 *
 * @param props.verdict the verdict key, e.g. "passed", "review", "failed"
 * @param props.verdicts the verdict labels from meta
 * @return the chip, or the raw key as a plain chip when meta does not know it
 */
export function VerdictBadge({ verdict, verdicts }: { verdict: string; verdicts: ToneLabel[] }) {
  const label = verdicts.find((item) => item.key === verdict);
  return <Chip tone={label?.tone ?? "plain"}>{label?.label ?? verdict}</Chip>;
}
