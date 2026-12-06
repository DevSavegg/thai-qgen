import { Link } from "react-router";
import type { JobRow } from "../../../api/types";
import { RowCard, RowList } from "../../../components/RowCard";
import { StatusChip } from "../../../components/StatusChip";
import { Day } from "../../../components/Time";
import { useT, type Catalog } from "../../../i18n";

/**
 * @param row a set row
 * @param t the set list words
 * @return the set's name for a list: the lesson title, "Topic: {topic}", or "Whole lessons"
 */
export function setTitle(row: JobRow, t: Catalog["library"]["sets"]): string {
  if (row.kind === "topic" && row.name !== t.wholeLessons) {
    return t.topic(row.name);
  }
  return row.name;
}

/**
 * One question set in a list: its name, "{kind} · {counts} · {setup} · {day}", its status chip
 * and a link to its How it works page.
 *
 * @param props.row the set
 * @return the row card
 */
export function JobRowCard({ row }: { row: JobRow }) {
  const t = useT().library.sets;
  const counts = row.status === "done" ? t.countsDone(row.n_items, row.n_passed) : t.countsAsked(row.n_asked);
  return (
    <RowCard
      title={setTitle(row, t)}
      to={`/jobs/${row.id}`}
      titleLang={row.lang}
      meta={
        <>
          {row.kind === "lesson" ? t.kindLesson : t.kindTopic} · {counts} · {row.setup_name} · <Day value={row.created_at} />
        </>
      }
      actions={
        <>
          <StatusChip status={row.status} progress={row.progress} withProgress />
          <Link className="quiet-link" to={`/jobs/${row.id}/inspector`}>
            {t.howItWorks}
          </Link>
        </>
      }
    />
  );
}

/**
 * @param props.rows the sets, newest first
 * @param props.label the list's accessible name
 * @return the list of set rows
 */
export function JobRows({ rows, label }: { rows: JobRow[]; label: string }) {
  return (
    <RowList label={label}>
      {rows.map((row) => (
        <JobRowCard key={row.id} row={row} />
      ))}
    </RowList>
  );
}
