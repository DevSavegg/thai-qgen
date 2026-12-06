import { Link } from "react-router";
import type { UploadOutcome, UploadResult } from "../../../api/types";
import { Chip } from "../../../components/Chip";
import { Notice } from "../../../components/Notice";
import { useT, type Catalog } from "../../../i18n";

/** The upload words of the catalog. */
type UploadText = Catalog["library"]["uploads"];

/**
 * @param outcome one file's outcome
 * @return the lesson's name for a sentence: its title, or its id
 */
function lessonName(outcome: UploadOutcome): string {
  return outcome.lesson?.title || outcome.lesson?.id || outcome.file;
}

/**
 * @param outcome one file's outcome
 * @param t the upload words
 * @return the composer's status sentence for it, e.g. "Added Photosynthesis."
 */
export function outcomeWords(outcome: UploadOutcome, t: UploadText): string {
  switch (outcome.status) {
    case "added":
      return t.added(lessonName(outcome));
    case "exists":
      return t.exists(lessonName(outcome));
    case "extracting":
      return outcome.ocr_pages ? t.extractingPages(outcome.file, outcome.ocr_pages) : t.extractingAll(outcome.file);
    default:
      return t.notAdded(outcome.file, outcome.error ?? "");
  }
}

/**
 * @param result the outcomes of one upload
 * @return the ids of the lessons it added or found, in upload order
 */
export function addedIds(result: UploadResult): string[] {
  return result.items
    .filter((outcome) => (outcome.status === "added" || outcome.status === "exists") && outcome.lesson)
    .map((outcome) => outcome.lesson?.id ?? "");
}

/**
 * @param result the outcomes of one upload
 * @return the extract tasks it started (PDFs read by OCR in the background)
 */
export function extractIds(result: UploadResult): number[] {
  return result.items.flatMap((outcome) => (outcome.extract_task === null ? [] : [outcome.extract_task]));
}

/**
 * One line of the upload report.
 *
 * @param props.outcome one file's outcome
 * @param props.languages language names from meta
 * @return the list item
 */
function OutcomeLine({ outcome, languages }: { outcome: UploadOutcome; languages: Record<string, string> }) {
  const t = useT().library.uploads;
  const file = <strong>{outcome.file}</strong>;
  if (outcome.status === "skipped") {
    return (
      <li>
        <Chip tone="bad">{t.notAddedChip}</Chip> {file}: {outcome.error}
      </li>
    );
  }
  if (outcome.status === "extracting") {
    const why = outcome.ocr_pages ? t.extractingWhyPages(outcome.ocr_pages) : t.extractingWhyAll;
    return (
      <li>
        <Chip tone="busy">{t.readingChip}</Chip> {file}: {why}
        {t.extractingTail}
      </li>
    );
  }
  const lesson = outcome.lesson;
  return (
    <li>
      {outcome.status === "added" ? <Chip tone="ok">{t.addedChip}</Chip> : <Chip tone="plain">{t.existsChip}</Chip>}{" "}
      {file}
      {lesson ? (
        <>
          {t.as}
          <Link to={`/lessons/${encodeURIComponent(lesson.id)}`} lang={lesson.lang}>
            {lesson.title ? `${lesson.title} (${lesson.id})` : lesson.id}
          </Link>
          {": "}
          {t.lessonFacts(languages[lesson.lang] ?? lesson.lang, lesson.chars, lesson.n_chunks)}
          {outcome.index_task !== null ? t.indexing : null}
        </>
      ) : null}
      {outcome.warnings.length ? (
        <ul className="warnings">
          {outcome.warnings.map((warning, index) => (
            <li key={index}>{warning}</li>
          ))}
        </ul>
      ) : null}
    </li>
  );
}

/**
 * The lessons page's report after an upload: one line per file.
 *
 * @param props.result the outcomes
 * @param props.languages language names from meta
 * @return an info notice with the list
 */
export function UploadReport({ result, languages }: { result: UploadResult; languages: Record<string, string> }) {
  const t = useT().library.uploads;
  return (
    <Notice kind="info" className="upload-report">
      <ul className="plain-list" aria-label={t.reportLabel}>
        {result.items.map((outcome, index) => (
          <OutcomeLine key={`${outcome.file}-${index}`} outcome={outcome} languages={languages} />
        ))}
      </ul>
    </Notice>
  );
}
