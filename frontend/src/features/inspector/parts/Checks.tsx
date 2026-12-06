import { Fragment } from "react";
import { Link } from "react-router";
import type { Lang } from "../../../api/types";
import { useT } from "../../../i18n";
import type { CheckCount, Inspector, PlanStage, TuneHint } from "../api";

/** Check rows carry these ids, so `#tune-{key}` links land on them. */
export const NO_ITEM = "no_item";
/** The hint key for a verifier reply that could not be read. */
export const VERIFIER_UNUSABLE = "verifier_unusable";

/**
 * @param text any text
 * @param limit most characters to keep
 * @return it on one line, cut with an ellipsis past the limit
 */
export function clip(text: string, limit: number): string {
  const flat = text.split(/\s+/).filter(Boolean).join(" ");
  return flat.length <= limit ? flat : `${flat.slice(0, limit - 1).trimEnd()}…`;
}

/**
 * @param props.count a check's counts in one column, or null when it did not run
 * @return "passed/ran", in the error colour when any failed, or "-"
 */
function Ratio({ count }: { count: CheckCount | null }) {
  if (!count) {
    return <>-</>;
  }
  const text = `${count.passed}/${count.passed + count.failed}`;
  return count.failed ? <span className="fails">{text}</span> : <>{text}</>;
}

/**
 * Where to tune a check: the stages it depends on, the cause, the constants to change and the
 * other levers.
 *
 * @param props.hint the check's hint
 * @param props.stages the pipeline's stages by number
 * @return the hint block
 */
export function TuneHintBlock({ hint, stages }: { hint: TuneHint; stages: Map<number, PlanStage> }) {
  const t = useT().library.inspector.checks;
  const names = hint.stages.map((n) => `${n} ${stages.get(n)?.name ?? ""}`.trim()).join(", ");
  return (
    <div className="tune">
      <strong>{t.tuneStage(names)}</strong> {hint.cause}{" "}
      <span className="knobs">
        {t.tuneKnobs}
        {hint.knobs.map((knob, index) => (
          <Fragment key={knob}>
            {index ? ", " : null}
            <code>{knob}</code>
          </Fragment>
        ))}
        {hint.levers ? t.tuneLevers(hint.levers) : null}.
      </span>
    </div>
  );
}

/**
 * The checks section body: pass counts per check in the first round, at the end of the job and
 * now, where to tune each failing check, and the questions failing one now.
 *
 * @param props.inspector the set's document
 * @param props.jobId the set id (links to its cards)
 * @param props.lang the set's language (question stems carry it)
 * @param props.hints where-to-tune hints by check
 * @param props.stages the pipeline's stages by number
 * @return the section body
 */
export function ChecksSection({
  inspector,
  jobId,
  lang,
  hints,
  stages,
}: {
  inspector: Inspector;
  jobId: number;
  lang: Lang | null;
  hints: Record<string, TuneHint>;
  stages: Map<number, PlanStage>;
}) {
  const t = useT().library.inspector.checks;
  const c = t.columns;
  const { rows, no_item: noItem, verifier_unusable: unusable, failing_items: failing } = inspector.checks;
  const tune = (key: string | null) => {
    const hint = key ? hints[key] : undefined;
    return hint ? <TuneHintBlock hint={hint} stages={stages} /> : <span className="muted">{t.noFailures}</span>;
  };
  return (
    <>
      <div className="table-wrap">
        <table className="checks">
          <caption className="visually-hidden">{c.check}</caption>
          <thead>
            <tr>
              <th scope="col">{c.check}</th>
              <th scope="col">{c.severity}</th>
              <th scope="col" className="num">
                {c.first}
              </th>
              <th scope="col" className="num">
                {c.final}
              </th>
              <th scope="col" className="num">
                {c.now}
              </th>
              <th scope="col">{c.tune}</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((row) => (
              <tr key={row.name} id={`tune-${row.name}`}>
                <td>
                  <code>{row.name}</code>
                </td>
                <td>{row.severity}</td>
                <td className="num">
                  <Ratio count={row.first} />
                </td>
                <td className="num">
                  <Ratio count={row.final} />
                </td>
                <td className="num">
                  <Ratio count={row.now} />
                </td>
                <td>{tune(row.hint_key)}</td>
              </tr>
            ))}
            {noItem ? (
              <tr id={`tune-${NO_ITEM}`}>
                <td>
                  <code>{t.noItem}</code>
                </td>
                <td>{t.reject}</td>
                <td className="num">{t.noItemCount(noItem)}</td>
                <td className="num" />
                <td className="num" />
                <td>{tune(NO_ITEM)}</td>
              </tr>
            ) : null}
            {unusable ? (
              <tr id={`tune-${VERIFIER_UNUSABLE}`}>
                <td>
                  <code>{t.verifierReply}</code>
                </td>
                <td>{t.reject}</td>
                <td className="num" />
                <td className="num" />
                <td className="num">{t.verifierCount(unusable)}</td>
                <td>{tune(VERIFIER_UNUSABLE)}</td>
              </tr>
            ) : null}
          </tbody>
        </table>
      </div>
      <p className="muted small">{t.note}</p>
      {failing.length ? (
        <>
          <h3>{t.failingTitle}</h3>
          <ul className="failing">
            {failing.map((item) => (
              <li key={item.item_id}>
                <Link to={`/jobs/${jobId}#item-${item.item_id}`}>{t.item(item.number)}</Link>
                {` (${item.chunk_id ?? t.chunkUnknown}): `}
                <span lang={lang ?? undefined}>{clip(item.stem, 120)}</span>
                <ul>
                  {item.failed.map((check, index) => (
                    <li key={`${check.name}-${index}`}>
                      <a href={`#tune-${check.hint_key ?? check.name}`}>
                        <code>{check.name}</code>
                      </a>
                      {check.severity === "warn" ? t.warning : null}
                      {check.detail ? `: ${check.detail}` : null}
                    </li>
                  ))}
                </ul>
              </li>
            ))}
          </ul>
        </>
      ) : null}
    </>
  );
}
