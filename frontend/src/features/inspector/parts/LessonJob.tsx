import { Fragment } from "react";
import { Badge } from "../../../components/Chip";
import { DataTable } from "../../../components/DataTable";
import { Disclosure } from "../../../components/Disclosure";
import { useT } from "../../../i18n";
import { number, share } from "../../../lib/format";
import type { Attempt, InspectorLesson, MixRow } from "../api";
import { CallBlock } from "./CallBlock";
import { NO_ITEM } from "./Checks";

/** The attempts table opens when it has at most this many rows. */
const ATTEMPTS_OPEN = 12;

/**
 * @param props.label "Bloom's level" or "Difficulty"
 * @param props.rows planned against requested shares
 * @return the mix table
 */
function MixTable({ label, rows }: { label: string; rows: MixRow[] }) {
  const t = useT().library.inspector.lesson.mixColumns;
  return (
    <DataTable
      className="mix"
      caption={label}
      rows={rows}
      rowKey={(row) => row.name}
      columns={[
        { header: label, cell: (row) => row.name },
        { header: t.planned, cell: (row) => row.planned, numeric: true },
        { header: t.plannedShare, cell: (row) => share(row.planned_share), numeric: true },
        { header: t.requestedShare, cell: (row) => share(row.requested_share), numeric: true },
      ]}
    />
  );
}

/**
 * @param props.attempt one attempt
 * @return its outcome: "no item" with a link to where to tune, "passed" or "failed"
 */
function Outcome({ attempt }: { attempt: Attempt }) {
  const t = useT().library.inspector.lesson;
  if (attempt.stem === null) {
    return (
      <span>
        <Badge tone="bad">{t.noItem}</Badge> <a href={`#tune-${NO_ITEM}`}>{t.whereToTune}</a>
      </span>
    );
  }
  return attempt.passed ? <Badge tone="ok">{t.passed}</Badge> : <Badge tone="bad">{t.failed}</Badge>;
}

/**
 * One lesson job of a set: its plan (slots per section, Bloom's and difficulty mix), the
 * section ranking, every generation call and every attempt.
 *
 * @param props.lesson the lesson job
 * @param props.topic true for a topic set (adds a line naming the lesson)
 * @return the section body
 */
export function LessonJobSection({ lesson, topic }: { lesson: InspectorLesson; topic: boolean }) {
  const i = useT().library.inspector;
  const t = i.lesson;
  const callLabel = i.call.label;
  const plan = lesson.plan;
  const attempts = [...lesson.attempts].sort((a, b) => a.slot - b.slot || a.round - b.round);
  const c = t.attemptColumns;
  return (
    <>
      {topic ? (
        <p className="muted">
          <span lang={lesson.lang}>{lesson.title ?? lesson.lesson_id}</span>
          {` · ${t.topicLine(lesson.n_chunks, plan?.n_slots ?? 0, lesson.seed)}`}
        </p>
      ) : null}
      <h3>{t.plan}</h3>
      {plan ? (
        <>
          <p>
            {t.planLine(plan.strategy, plan.n_slots, plan.covered, lesson.n_chunks, share(plan.coverage), plan.heading_only)}
          </p>
          <DataTable
            caption={t.plan}
            rows={plan.rows}
            rowKey={(row) => row.chunk_id}
            columns={[
              { header: t.planColumns.chunk, cell: (row) => row.chunk_id },
              { header: t.planColumns.heading, cell: (row) => <span lang={lesson.lang}>{row.heading ?? ""}</span> },
              { header: t.planColumns.tokens, cell: (row) => number(row.tokens), numeric: true },
              { header: t.planColumns.slots, cell: (row) => row.slots, numeric: true },
              { header: t.planColumns.levels, cell: (row) => row.levels },
            ]}
          />
          <div className="mixes">
            <MixTable label={t.bloom} rows={plan.bloom} />
            <MixTable label={t.difficulty} rows={plan.difficulty} />
          </div>
        </>
      ) : null}
      {lesson.ranking ? (
        <>
          <h3>{lesson.ranking.label}</h3>
          <DataTable
            caption={lesson.ranking.label}
            rows={lesson.ranking.rows}
            rowKey={(row, index) => `${row.chunk_id ?? ""}-${index}`}
            columns={[
              { header: t.rankingColumns.rank, cell: (row) => row.rank ?? "-", numeric: true },
              { header: t.rankingColumns.chunk, cell: (row) => row.chunk_id ?? "-" },
              { header: t.rankingColumns.heading, cell: (row) => <span lang={lesson.lang}>{row.heading ?? ""}</span> },
              { header: t.rankingColumns.score, cell: (row) => number(row.score, 4), numeric: true },
            ]}
          />
        </>
      ) : null}
      <h3>{t.calls(lesson.calls.length)}</h3>
      {lesson.calls.map((call, position) => (
        <CallBlock key={`${call.index}-${position}`} call={call} label={callLabel(position + 1)} lang={lesson.lang} />
      ))}
      <h3>{t.attempts}</h3>
      <Disclosure
        label={t.attemptsToggle(attempts.length)}
        className="attempts-list"
        defaultOpen={attempts.length <= ATTEMPTS_OPEN}
      >
        <DataTable
          className="attempts"
          caption={t.attempts}
          rows={attempts}
          rowKey={(attempt, index) => `${attempt.slot}-${attempt.round}-${index}`}
          columns={[
            { header: c.slot, cell: (attempt) => attempt.slot, numeric: true },
            { header: c.round, cell: (attempt) => (attempt.round === 0 ? t.firstTry : t.repair(attempt.round)) },
            { header: c.kept, cell: (attempt) => (attempt.kept ? t.kept : "") },
            { header: c.result, cell: (attempt) => <Outcome attempt={attempt} /> },
            {
              header: c.failed,
              cell: (attempt) => (
                <>
                  {attempt.failures.map((name, index) => (
                    <Fragment key={name}>
                      {index ? ", " : null}
                      <a href={`#tune-${name}`}>{name}</a>
                    </Fragment>
                  ))}
                  {attempt.warnings.length ? t.warnings(attempt.warnings.join(", ")) : null}
                </>
              ),
            },
            {
              header: c.question,
              cell: (attempt) => <span lang={lesson.lang}>{attempt.stem ?? attempt.error ?? ""}</span>,
            },
          ]}
        />
      </Disclosure>
    </>
  );
}
