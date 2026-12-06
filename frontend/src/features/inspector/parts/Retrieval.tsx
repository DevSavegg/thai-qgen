import { DataTable } from "../../../components/DataTable";
import { Facts, type Fact } from "../../../components/Facts";
import { useT } from "../../../i18n";
import { number, seconds } from "../../../lib/format";
import type { Retrieval } from "../api";
import { clip } from "./Checks";

/** Characters of a hit's text the table shows. */
const PREVIEW_CHARS = 160;

/**
 * A topic set's library search: what was asked, how, where and how long it took, then every
 * hit with its fused score split into the BM25 and dense parts.
 *
 * @param props.retrieval the search record
 * @return the section body
 */
export function RetrievalSection({ retrieval }: { retrieval: Retrieval }) {
  const t = useT().library.inspector.retrieval;
  const mode = retrieval.mode_used ?? retrieval.mode ?? "-";
  const hybrid = mode === "hybrid";
  const k = retrieval.rrf_k ?? 1;
  const timings = Object.entries(retrieval.timings)
    .map(([name, value]) => `${name} ${seconds(value)}`)
    .join(", ");
  const total = Object.values(retrieval.timings).reduce((sum, value) => sum + value, 0);
  const allocation = Object.entries(retrieval.allocation)
    .map(([lesson, n]) => `${lesson} ${n}`)
    .join(", ");
  const facts: Fact[] = [
    { term: t.query, value: retrieval.query ?? "-" },
    {
      term: t.mode,
      value:
        mode +
        (retrieval.mode && retrieval.mode !== mode ? t.modeFallback(retrieval.mode) : "") +
        (hybrid && retrieval.rrf_k !== null ? t.rrf(retrieval.rrf_k) : ""),
    },
    {
      term: t.searched,
      value:
        (retrieval.lesson_ids.length ? retrieval.lesson_ids.join(", ") : t.allLessons) +
        (retrieval.embedder ? t.embedderSuffix(retrieval.embedder) : ""),
    },
  ];
  if (timings) {
    facts.push({ term: t.time, value: `${seconds(total)} (${timings})` });
  }
  if (retrieval.whole_lessons?.length) {
    facts.push({ term: t.wholeLessons, value: retrieval.whole_lessons.join(", ") });
  }
  facts.push({ term: t.perLesson, value: allocation || t.none });

  const c = t.columns;
  return (
    <>
      <Facts facts={facts} />
      {retrieval.errors.length ? (
        <div className="errors">
          <ul>
            {retrieval.errors.map((error, index) => (
              <li key={index}>{error}</li>
            ))}
          </ul>
        </div>
      ) : null}
      {retrieval.hits.length ? (
        <DataTable
          className="hits"
          caption={c.rank}
          rows={retrieval.hits}
          rowKey={(hit) => `${hit.rank}-${hit.chunk_id}`}
          columns={[
            { header: c.rank, cell: (hit) => hit.rank, numeric: true },
            { header: c.chunk, cell: (hit) => <span className="nowrap">{hit.chunk_id}</span> },
            {
              header: c.heading,
              cell: (hit) => (
                <div>
                  <strong>{hit.heading ?? ""}</strong>
                  <div className="preview">{clip(hit.preview, PREVIEW_CHARS)}</div>
                </div>
              ),
            },
            { header: c.fused, cell: (hit) => number(hit.score, 4), numeric: true },
            { header: c.fromBm25, cell: (hit) => (hybrid ? number(hit.from_bm25, 4) : "-"), numeric: true },
            { header: c.fromDense, cell: (hit) => (hybrid ? number(hit.from_dense, 4) : "-"), numeric: true },
            {
              header: c.bm25,
              cell: (hit) => (hit.bm25_rank === null ? "-" : `${hit.bm25_rank} (${number(hit.bm25_score, 2)})`),
            },
            {
              header: c.dense,
              cell: (hit) => (hit.dense_rank === null ? "-" : `${hit.dense_rank} (${number(hit.dense_score, 3)})`),
            },
            { header: c.items, cell: (hit) => hit.slots, numeric: true },
          ]}
        />
      ) : null}
      {hybrid ? <p className="muted small">{t.note(k)}</p> : null}
    </>
  );
}
