import type { Lang } from "../../../api/types";
import { Disclosure } from "../../../components/Disclosure";
import { useT } from "../../../i18n";
import { seconds, when } from "../../../lib/format";
import type { HistoryEntry, PlanStage } from "../api";
import { CallBlock } from "./CallBlock";
import { VERIFIER_UNUSABLE } from "./Checks";
import { StageTable } from "./Stages";

/**
 * @param detail a failed check's detail
 * @param name the check's name
 * @return the where-to-tune anchor key for it
 */
function hintKey(detail: string | null, name: string): string {
  return detail?.startsWith("Verifier reply unusable") ? VERIFIER_UNUSABLE : name;
}

/**
 * Every regeneration and re-check of the set's questions, one collapsed block each: the stems
 * before and after, the checks it failed, its stages and its model call.
 *
 * @param props.history the entries, oldest first
 * @param props.lang the set's language
 * @param props.stages the pipeline's stages by number
 * @return the section body
 */
export function HistorySection({
  history,
  lang,
  stages,
}: {
  history: HistoryEntry[];
  lang: Lang | null;
  stages: Map<number, PlanStage>;
}) {
  const t = useT().library.inspector.history;
  if (!history.length) {
    return <p className="muted">{t.empty}</p>;
  }
  return (
    <>
      {history.map((entry) => {
        const outcome = !entry.changed ? t.noNewItem : entry.passed ? t.passes : t.fails;
        const label = (
          <>
            <strong>{t.title(t.kinds[entry.kind] ?? entry.kind, entry.number ?? entry.item_id)}</strong>
            {` · ${when(entry.created_at)} · `}
            {entry.round !== null ? `${t.round(entry.round, entry.seed)} · ` : null}
            {`${outcome} · ${seconds(entry.seconds)}`}
          </>
        );
        const total = entry.trace.reduce((sum, row) => sum + row.seconds, 0);
        return (
          <Disclosure key={entry.id} label={label} className="call">
            {entry.kind === "regenerate" ? (
              <p>
                {t.before}
                <span lang={lang ?? undefined}>{entry.before_stem ?? ""}</span>
                <br />
                {t.after}
                <span lang={lang ?? undefined}>{entry.after_stem ?? "-"}</span>
              </p>
            ) : null}
            {entry.failed_checks.length ? (
              <ul>
                {entry.failed_checks.map((check, index) => (
                  <li key={`${check.name}-${index}`}>
                    <a href={`#tune-${hintKey(check.detail, check.name)}`}>
                      <code>{check.name}</code>
                    </a>
                    {check.detail ? `: ${check.detail}` : null}
                  </li>
                ))}
              </ul>
            ) : null}
            {entry.errors.length ? (
              <ul className="errors">
                {entry.errors.map((error, index) => (
                  <li key={index}>{error}</li>
                ))}
              </ul>
            ) : null}
            {entry.trace.length ? (
              <StageTable group={{ lesson_id: null, total_s: total, rows: entry.trace }} stages={stages} />
            ) : null}
            {entry.call ? <CallBlock call={entry.call} label={t.call} lang={lang} /> : null}
          </Disclosure>
        );
      })}
    </>
  );
}
