import { useQuery } from "@tanstack/react-query";
import { Link, useNavigate, useParams } from "react-router";
import { errorText, isApiError } from "../../../api/errors";
import { metaQuery } from "../../../api/queries";
import type { LessonDetail, Meta, Task } from "../../../api/types";
import { Badge } from "../../../components/Chip";
import { useConfirm } from "../../../components/ConfirmDialog";
import { DataTable } from "../../../components/DataTable";
import { Disclosure } from "../../../components/Disclosure";
import { Facts } from "../../../components/Facts";
import { Icon } from "../../../components/Icon";
import { Notice } from "../../../components/Notice";
import { PageHead } from "../../../components/PageHead";
import { PageLoading } from "../../../components/PageLoading";
import { ProgressBar } from "../../../components/ProgressBar";
import { Day } from "../../../components/Time";
import { useToast } from "../../../components/Toasts";
import { useT } from "../../../i18n";
import { number, plural, seconds, when } from "../../../lib/format";
import { useDocumentTitle } from "../../../lib/useDocumentTitle";
import { useTaskWatch } from "../../../lib/useTaskWatch";
import { NotFoundPage } from "../../../pages/NotFoundPage";
import { lessonQuery, useDeleteLesson } from "../api";
import "../library.css";
import { JobRows } from "../sets-list/JobRowCard";

/** A lesson's page record opens its table when it has at most this many pages. */
const PAGES_OPEN = 30;
/** Every section opens when the lesson has at most this many. */
const SECTIONS_OPEN = 2;

/** One PDF page as the lesson page record holds it. */
type PageRow = NonNullable<NonNullable<LessonDetail["extraction"]>["page_info"]>[number];

/**
 * One lesson (`/lessons/:lessonId`): how its PDF pages were read, its sections with the topic
 * index state, chunking details, and the question sets made from it.
 *
 * @return the page
 */
export function LessonPage() {
  const t = useT();
  const { lessonId = "" } = useParams();
  const meta = useQuery(metaQuery());
  const lesson = useQuery(lessonQuery(lessonId));
  const data = lesson.data;
  useDocumentTitle(data ? data.lesson.title || data.lesson.id : null);

  if (isApiError(lesson.error) && lesson.error.status === 404) {
    return <NotFoundPage what={t.library.lesson.notFound(lessonId)} />;
  }
  if (lesson.isError) {
    return <Notice kind="error">{errorText(lesson.error, t.common.errors.network)}</Notice>;
  }
  if (!data || !meta.data) {
    return <PageLoading />;
  }
  return <Lesson detail={data} meta={meta.data} />;
}

/**
 * @param props.detail the lesson
 * @param props.meta labels and the pipeline's chunk sizes
 * @return the lesson's page body
 */
function Lesson({ detail, meta }: { detail: LessonDetail; meta: Meta }) {
  const t = useT();
  const l = t.library.lesson;
  const navigate = useNavigate();
  const confirm = useConfirm();
  const remove = useDeleteLesson();
  const { toast } = useToast();
  const { lesson, chunks } = detail;
  const id = encodeURIComponent(lesson.id);
  const language = meta.languages[lesson.lang] ?? lesson.lang;
  const indexTask = detail.index_task;
  const watched = useTaskWatch(indexTask?.active ? [indexTask.id] : []);
  const indexing: Task | null = indexTask ? (watched[indexTask.id] ?? indexTask) : null;

  const onDelete = async () => {
    if (!(await confirm(l.deleteConfirm(lesson.id), { confirmLabel: t.library.lessons.delete, danger: true }))) {
      return;
    }
    remove.mutate(lesson.id, {
      onSuccess: () => {
        toast(t.library.lessons.deleted(lesson.id));
        navigate("/lessons");
      },
      onError: (error) => toast(errorText(error, t.common.errors.network)),
    });
  };

  return (
    <>
      <PageHead
        title={lesson.title || lesson.id}
        lang={lesson.lang}
        eyebrow={l.eyebrow}
        crumbs={
          <Link className="back-link" to="/lessons">
            <Icon name="back" />
            <span>{l.back}</span>
          </Link>
        }
        lede={
          <>
            {t.library.uploads.lessonFacts(language, lesson.chars, chunks.length)}
            {l.added}
            <Day value={lesson.created_at} />
            {lesson.source ? l.from(lesson.source) : null}
          </>
        }
        actions={
          <>
            <Link className="button primary" to={`/?lesson=${id}`}>
              {l.makeQuestions}
            </Link>
            <Link className="button" to={`/?lesson=${id}&mode=topic`}>
              {l.askTopic}
            </Link>
            <button type="button" className="button quiet" onClick={() => void onDelete()} disabled={remove.isPending}>
              <Icon name="trash" />
              <span>{l.delete}</span>
            </button>
          </>
        }
      />

      {detail.extraction?.page_info?.length ? <PagesRead detail={detail} /> : null}

      <section aria-labelledby="sections-title">
        <h2 id="sections-title" className="section-title">
          {l.sectionsTitle(chunks.length)}
        </h2>
        {detail.index_line ? <p className="muted index-line">{detail.index_line}</p> : null}
        {indexing?.active ? (
          <div className="task-row index-task">
            <span className="task-name">{l.indexingLabel(lesson.id)}</span>
            <ProgressBar value={indexing.progress} label={l.indexingLabel(lesson.id)} />
            <span className="task-message">{indexing.message}</span>
          </div>
        ) : null}
        <div className="section-list">
          {chunks.map((chunk) => (
            <Disclosure
              key={chunk.id}
              className="section-item"
              defaultOpen={chunks.length <= SECTIONS_OPEN}
              label={
                <>
                  <span className="section-num">{chunk.index + 1}</span>
                  <span lang={lesson.lang}>{chunk.heading || l.untitled}</span>
                  <span className="muted"> · {plural(chunk.chars, "character")}</span>
                </>
              }
            >
              <div className="passage" lang={lesson.lang}>
                {chunk.text}
              </div>
            </Disclosure>
          ))}
        </div>
        <Disclosure label={l.details} className="engineer">
          <Facts
            facts={[
              { term: l.facts.id, value: lesson.id },
              { term: l.facts.language, value: language },
              { term: l.facts.source, value: lesson.source || "-" },
              { term: l.facts.added, value: when(lesson.created_at) },
              { term: l.facts.size, value: l.size(number(lesson.chars), chunks.length) },
              {
                term: l.facts.chunking,
                value: l.chunking(
                  lesson.chunk_max_tokens,
                  lesson.chunk_min_tokens,
                  meta.chunking.max_tokens,
                  meta.chunking.min_tokens,
                ),
              },
            ]}
          />
          <DataTable
            caption={l.details}
            rows={chunks}
            rowKey={(chunk) => chunk.id}
            columns={[
              { header: l.chunkColumns.chunk, cell: (chunk) => `#${chunk.index}` },
              { header: l.chunkColumns.heading, cell: (chunk) => <span lang={lesson.lang}>{chunk.heading ?? ""}</span> },
              { header: l.chunkColumns.tokens, cell: (chunk) => number(chunk.n_tokens), numeric: true },
              { header: l.chunkColumns.chars, cell: (chunk) => number(chunk.chars), numeric: true },
              { header: l.chunkColumns.offsets, cell: (chunk) => `${chunk.start}-${chunk.end}`, numeric: true },
            ]}
          />
        </Disclosure>
      </section>

      {detail.sets.length ? (
        <section aria-labelledby="lesson-sets-title">
          <h2 id="lesson-sets-title" className="section-title">
            {l.setsTitle}
          </h2>
          <JobRows rows={detail.sets} label={l.setsTitle} />
        </section>
      ) : null}
    </>
  );
}

/**
 * "Pages: how it was read": the summary line, one row per PDF page, and the reader's warnings.
 *
 * @param props.detail the lesson (with a page record)
 * @return the section
 */
function PagesRead({ detail }: { detail: LessonDetail }) {
  const l = useT().library.lesson;
  const extraction = detail.extraction;
  const pages: PageRow[] = extraction?.page_info ?? [];
  const tone = (method: PageRow["method"]) => (method === "text" ? "ok" : method === "ocr" ? "warn" : "plain");
  const note = (page: PageRow) =>
    page.error || (page.cut_off ? l.cutOff : page.needs_ocr && page.method !== "ocr" ? l.wouldOcr : "");
  return (
    <section aria-labelledby="pages-title">
      <h2 id="pages-title" className="section-title">
        {l.pagesTitle}
      </h2>
      {detail.extraction_line ? <p>{detail.extraction_line}</p> : null}
      <Disclosure label={l.pagesToggle(pages.length)} className="pages" defaultOpen={pages.length <= PAGES_OPEN}>
        <DataTable
          caption={l.pagesTitle}
          rows={pages}
          rowKey={(page, index) => page.number ?? index}
          columns={[
            { header: l.pageColumns.page, cell: (page) => page.number ?? "-" },
            {
              header: l.pageColumns.readFrom,
              cell: (page) => <Badge tone={tone(page.method)}>{l.methods[page.method ?? ""] ?? page.method ?? "-"}</Badge>,
            },
            { header: l.pageColumns.chars, cell: (page) => number(page.chars), numeric: true },
            { header: l.pageColumns.textLayer, cell: (page) => number(page.text_chars), numeric: true },
            {
              header: l.pageColumns.picture,
              cell: (page) => (page.image_share === null || page.image_share === undefined ? "-" : number(page.image_share * 100)),
              numeric: true,
            },
            {
              header: l.pageColumns.ocr,
              cell: (page) => (page.ocr_seconds === null || page.ocr_seconds === undefined ? "-" : seconds(page.ocr_seconds)),
              numeric: true,
            },
            { header: l.pageColumns.model, cell: (page) => page.model ?? "" },
            { header: l.pageColumns.note, cell: (page) => <span className="muted">{note(page)}</span> },
          ]}
        />
      </Disclosure>
      {extraction?.warnings?.length ? (
        <ul className="warnings">
          {extraction.warnings.map((warning, index) => (
            <li key={index}>{warning}</li>
          ))}
        </ul>
      ) : null}
    </section>
  );
}
