import { useQuery } from "@tanstack/react-query";
import { useState } from "react";
import { Link, useNavigate } from "react-router";
import { errorText } from "../../../api/errors";
import { metaQuery } from "../../../api/queries";
import type { LessonSummary, UploadResult } from "../../../api/types";
import { useConfirm } from "../../../components/ConfirmDialog";
import { EmptyState } from "../../../components/EmptyState";
import { Icon } from "../../../components/Icon";
import { Notice } from "../../../components/Notice";
import { PageHead } from "../../../components/PageHead";
import { PageLoading } from "../../../components/PageLoading";
import { RowCard, RowList } from "../../../components/RowCard";
import { Day } from "../../../components/Time";
import { useToast } from "../../../components/Toasts";
import { useT } from "../../../i18n";
import { useDocumentTitle } from "../../../lib/useDocumentTitle";
import { lessonsQuery, useDeleteLesson } from "../api";
import "../library.css";
import { FormDropZone } from "../uploads/DropZone";
import { extractIds, UploadReport } from "../uploads/outcomes";
import { ReadingPdfs, useExtractTasks } from "../uploads/ReadingPdfs";
import { SampleButtons } from "../uploads/SampleButtons";

/**
 * Lessons (`/lessons`): add lesson files (with the OCR choice), follow PDFs being read, and the
 * library newest first with each lesson's facts and actions.
 *
 * @return the page
 */
export function LessonsPage() {
  const t = useT();
  const l = t.library.lessons;
  useDocumentTitle(l.title);
  const navigate = useNavigate();
  const meta = useQuery(metaQuery());
  const lessons = useQuery(lessonsQuery());
  const [report, setReport] = useState<UploadResult | null>(null);
  const [refusal, setRefusal] = useState<string | null>(null);
  const [started, setStarted] = useState<number[]>([]);
  // Failed PDFs stay in the list with their error, so no toast repeats it.
  const extracting = useExtractTasks(lessons.data?.extracting ?? [], started, { onFailed: () => undefined });
  const failed = meta.error ?? lessons.error;

  const toSample = (lessonId: string) => navigate(`/?lesson=${encodeURIComponent(lessonId)}`);

  return (
    <>
      <PageHead title={l.title} lede={l.lede} />
      {refusal ? <Notice kind="error">{refusal}</Notice> : null}
      {failed ? <Notice kind="error">{errorText(failed, t.common.errors.network)}</Notice> : null}
      {report && meta.data ? <UploadReport result={report} languages={meta.data.languages} /> : null}
      {meta.data && lessons.data ? (
        <>
          <FormDropZone
            accept={meta.data.upload_accept}
            maxMb={lessons.data.max_upload_mb}
            ocrChoices={meta.data.ocr_choices}
            defaultOcr={meta.data.default_ocr}
            ocrModel={meta.data.default_ocr_model}
            onUploaded={(result) => {
              setRefusal(null);
              setReport(result);
              const tasks = extractIds(result);
              if (tasks.length) {
                setStarted((current) => [...current, ...tasks]);
              }
            }}
            onRefused={(message) => {
              setReport(null);
              setRefusal(message);
            }}
          />
          <ReadingPdfs tasks={extracting} showDone />
          {lessons.data.items.length ? (
            <>
              <h2 className="section-title">{l.count(lessons.data.items.length)}</h2>
              <RowList label={l.title}>
                {lessons.data.items.map((lesson) => (
                  <LessonRow key={lesson.id} lesson={lesson} />
                ))}
              </RowList>
            </>
          ) : (
            <EmptyState
              title={l.emptyTitle}
              text={l.emptyText}
              actions={
                <SampleButtons samples={lessons.data.samples} languages={meta.data.languages} onAdded={toSample} />
              }
            />
          )}
        </>
      ) : failed ? null : (
        <PageLoading />
      )}
    </>
  );
}

/**
 * One lesson: its title, "{facts} · {how read} · added {day}", its file and id, and the
 * Make questions and Delete actions.
 *
 * @param props.lesson the lesson
 * @return the row card
 */
function LessonRow({ lesson }: { lesson: LessonSummary }) {
  const t = useT();
  const l = t.library.lessons;
  const confirm = useConfirm();
  const remove = useDeleteLesson();
  const { toast } = useToast();
  const id = encodeURIComponent(lesson.id);

  const onDelete = async () => {
    if (!(await confirm(l.deleteConfirm(lesson.id), { confirmLabel: l.delete, danger: true }))) {
      return;
    }
    remove.mutate(lesson.id, {
      onSuccess: () => toast(l.deleted(lesson.id)),
      onError: (error) => toast(errorText(error, t.common.errors.network)),
    });
  };

  return (
    <RowCard
      title={lesson.title || lesson.id}
      to={`/lessons/${id}`}
      titleLang={lesson.lang}
      meta={
        <>
          {lesson.facts} · {lesson.how_read} · {l.added}
          <Day value={lesson.created_at} />
        </>
      }
      sub={
        <>
          {lesson.source ? `${lesson.source} ` : null}(<span className="mono">{lesson.id}</span>)
        </>
      }
      actions={
        <>
          <Link className="button" to={`/?lesson=${id}`}>
            {l.makeQuestions}
          </Link>
          <button type="button" className="button quiet" onClick={() => void onDelete()} disabled={remove.isPending}>
            <Icon name="trash" />
            <span>{l.delete}</span>
          </button>
        </>
      }
    />
  );
}
