import { Fragment } from "react";
import { Disclosure } from "../../../components/Disclosure";
import { useT } from "../../../i18n";
import { number, pyFixed, seconds, share } from "../../../lib/format";
import type { Inspector, PlanStage, StageGroup, StageRow } from "../api";

/** The narrowest bar a timeline draws, as a share of the job's time. */
export const TIMELINE_MIN_SHARE = 0.004;

/**
 * @param value seconds, or null
 * @return them to one decimal, or "-"
 */
function tenths(value: number | null | undefined): string {
  return value === null || value === undefined ? "-" : pyFixed(value, 1);
}

/**
 * @param row a stage
 * @return its tokens as "in + out", or "-" when the stage called no model
 */
function tokens(row: StageRow): string {
  if (row.tokens_in === null && row.tokens_out === null) {
    return "-";
  }
  return `${number(row.tokens_in)} + ${number(row.tokens_out)}`;
}

/**
 * One trace as bars: each bar is as long as its stage took and starts where the one before
 * ended.
 *
 * @param props.group the trace
 * @return the timeline panel
 */
export function Timeline({ group }: { group: StageGroup }) {
  const t = useT().library.inspector.stages;
  if (!group.rows.length) {
    return <p className="field-hint">{t.empty}</p>;
  }
  return (
    <div className="timeline">
      <ol className="tl-rows" aria-label={t.timelineLabel}>
        {group.rows.map((row, index) => {
          const width = Math.max(row.share, TIMELINE_MIN_SHARE);
          const left = Math.max(0, Math.min(row.offset, 1 - width));
          const extra = [
            row.speed === null ? null : t.tokensPerSecond(number(row.speed, 1)),
            row.timing.load_s === null || row.timing.load_s === undefined ? null : t.load(tenths(row.timing.load_s)),
          ].filter(Boolean);
          return (
            <li className="tl-row" key={`${row.name}-${index}`}>
              <span className="tl-name">
                <span className="tl-num">{row.plan_row ?? ""}</span>
                <code>{row.name}</code>
              </span>
              <span className="tl-track" aria-hidden="true">
                <span className="tl-bar" style={{ left: `${(100 * left).toFixed(2)}%`, width: `${(100 * width).toFixed(2)}%` }} />
              </span>
              <span className="tl-secs">
                {seconds(row.seconds)}
                <span className="tl-share"> {share(row.share)}</span>
              </span>
              <span className="tl-info">{extra.join(" · ")}</span>
            </li>
          );
        })}
      </ol>
      <p className="tl-total">
        {t.total}
        <strong>{seconds(group.total_s)}</strong>
      </p>
    </div>
  );
}

/**
 * Every number of one trace: seconds, share, tokens, speed, model time, what the stage
 * produced and what to tune if it is slow, with a total row.
 *
 * @param props.group the trace
 * @param props.stages the pipeline's stages by number
 * @return the table
 */
export function StageTable({ group, stages }: { group: StageGroup; stages: Map<number, PlanStage> }) {
  const t = useT().library.inspector.stages;
  const c = t.columns;
  return (
    <div className="table-wrap">
      <table className="stages">
        <caption className="visually-hidden">{t.numbers}</caption>
        <thead>
          <tr>
            <th scope="col">{c.number}</th>
            <th scope="col">{c.stage}</th>
            <th scope="col" className="num">
              {c.seconds}
            </th>
            <th scope="col">{c.share}</th>
            <th scope="col" className="num">
              {c.tokens}
            </th>
            <th scope="col" className="num">
              {c.speed}
            </th>
            <th scope="col">{c.timing}</th>
            <th scope="col">{c.produced}</th>
            <th scope="col">{c.ifSlow}</th>
          </tr>
        </thead>
        <tbody>
          {group.rows.map((row, index) => {
            const plan = row.plan_row === null ? undefined : stages.get(row.plan_row);
            return (
              <tr key={`${row.name}-${index}`}>
                <td>{plan ? plan.number : ""}</td>
                <td>
                  <span title={plan ? t.stageTitle(plan.number, plan.name, plan.measured_by) : undefined}>{row.name}</span>
                </td>
                <td className="num">{seconds(row.seconds)}</td>
                <td>
                  <span className="share">
                    <span className="track" aria-hidden="true">
                      <span className="bar" style={{ width: `${Math.round(100 * row.share)}%` }} />
                    </span>
                    {share(row.share)}
                  </span>
                </td>
                <td className="num">{tokens(row)}</td>
                <td className="num">{row.speed === null ? "-" : number(row.speed, 1)}</td>
                <td className="nowrap">
                  {`${tenths(row.timing.load_s)} · ${tenths(row.timing.prompt_s)} · ${tenths(row.timing.generate_s)} s`}
                </td>
                <td>{row.describe}</td>
                <td>
                  <span className="muted">{row.if_slow ?? plan?.if_slow ?? ""}</span>
                </td>
              </tr>
            );
          })}
          <tr>
            <td />
            <td>
              <strong>{t.totalRow}</strong>
            </td>
            <td className="num">
              <strong>{seconds(group.total_s)}</strong>
            </td>
            <td colSpan={6} />
          </tr>
        </tbody>
      </table>
    </div>
  );
}

/**
 * The Stages section body: the job's timeline and table, then one pair per lesson job of a
 * topic set, and how to read them.
 *
 * @param props.inspector the set's document
 * @param props.stages the pipeline's stages by number
 * @return the section body
 */
export function StagesSection({ inspector, stages }: { inspector: Inspector; stages: Map<number, PlanStage> }) {
  const t = useT().library.inspector.stages;
  return (
    <>
      <Timeline group={inspector.stages.job} />
      <Disclosure label={t.numbers} className="stage-numbers">
        <StageTable group={inspector.stages.job} stages={stages} />
      </Disclosure>
      {inspector.stages.lessons.map((group, index) => (
        <Fragment key={group.lesson_id ?? index}>
          <h3>{t.lessonJob(group.lesson_id ?? "-")}</h3>
          <Timeline group={group} />
          <Disclosure label={t.numbers} className="stage-numbers">
            <StageTable group={group} stages={stages} />
          </Disclosure>
        </Fragment>
      ))}
      <p className="field-hint">{t.hint}</p>
    </>
  );
}
