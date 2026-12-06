import { useId, useState } from "react";
import type { LessonSummary } from "../../../api/types";
import { FieldError, FieldHint } from "../../../components/FieldHint";
import { Icon } from "../../../components/Icon";
import { useT } from "../../../i18n";
import { matchesFinder, type ComposerValues } from "./form";

/**
 * One lesson as a chip: the input covers the chip, a round mark (square for checkboxes) shows
 * the pick, and the text gives the title and "{language} · {n} sections".
 *
 * @param props.lesson the lesson
 * @param props.type radio in lesson mode, checkbox in topic mode
 * @param props.name the input's name
 * @param props.checked whether it is picked
 * @param props.hidden true when the finder hides it
 * @param props.language the lesson language's name
 * @param props.onChange called when the input changes
 * @return the chip
 */
function LessonChip({
  lesson,
  type,
  name,
  checked,
  hidden,
  language,
  onChange,
}: {
  lesson: LessonSummary;
  type: "radio" | "checkbox";
  name: string;
  checked: boolean;
  hidden: boolean;
  language: string;
  onChange: (checked: boolean) => void;
}) {
  const t = useT().library.composer;
  return (
    <label className="lesson-chip" hidden={hidden}>
      <input
        type={type}
        name={name}
        value={lesson.id}
        checked={checked}
        onChange={(event) => onChange(event.currentTarget.checked)}
      />
      <span className="lesson-chip-mark" aria-hidden="true">
        <Icon name="check" />
      </span>
      <span className="lesson-chip-text">
        <span className="lesson-chip-title" lang={lesson.lang}>
          {lesson.title || lesson.id}
        </span>
        <span className="lesson-chip-meta">{t.chipMeta(language, lesson.n_chunks)}</span>
      </span>
    </label>
  );
}

/**
 * The composer's lesson step: a finder when the library is long, then either the lesson radios
 * (lesson mode) or the lesson checkboxes (topic mode). Lessons come newest first.
 *
 * @param props.lessons the library, newest first
 * @param props.values the composer values (mode and picks)
 * @param props.languages language names from meta
 * @param props.filterMin the finder shows with more lessons than this
 * @param props.error the message for the lesson step, or null
 * @param props.onPick called with the lesson picked in lesson mode
 * @param props.onTick called with the ticked lessons in topic mode
 * @return the lesson groups
 */
export function LessonPicker({
  lessons,
  values,
  languages,
  filterMin,
  error,
  onPick,
  onTick,
}: {
  lessons: LessonSummary[];
  values: ComposerValues;
  languages: Record<string, string>;
  filterMin: number;
  error: string | null;
  onPick: (id: string) => void;
  onTick: (ids: string[]) => void;
}) {
  const t = useT().library.composer;
  const id = useId();
  const [query, setQuery] = useState("");
  const visible = lessons.map((lesson) => matchesFinder(lesson, query));
  const anyVisible = visible.some(Boolean);
  const hintId = `${id}-hint`;
  const errorId = `${id}-error`;
  const describedBy = [hintId, error ? errorId : ""].filter(Boolean).join(" ");
  const lessonMode = values.mode === "lesson";

  if (!lessons.length) {
    return <p className="muted">{t.noLessons}</p>;
  }

  return (
    <>
      {lessons.length > filterMin ? (
        <div className="chip-finder">
          <label htmlFor={`${id}-finder`}>{t.finder}</label>
          <input
            id={`${id}-finder`}
            type="search"
            autoComplete="off"
            value={query}
            onChange={(event) => setQuery(event.currentTarget.value)}
          />
        </div>
      ) : null}
      <fieldset
        className={`chip-group ${lessonMode ? "mode-lesson" : "mode-topic"}`}
        id={lessonMode ? "field-lesson_id" : "field-lesson_ids"}
        aria-describedby={describedBy}
      >
        <legend className="field-label">{lessonMode ? t.lessonLegend : t.topicLegend}</legend>
        <FieldHint id={hintId}>{lessonMode ? t.lessonHint : t.topicHint}</FieldHint>
        <div className="chips">
          {lessons.map((lesson, index) =>
            lessonMode ? (
              <LessonChip
                key={lesson.id}
                lesson={lesson}
                type="radio"
                name="lesson_id"
                checked={values.lesson_id === lesson.id}
                hidden={!visible[index]}
                language={languages[lesson.lang] ?? lesson.lang}
                onChange={(checked) => checked && onPick(lesson.id)}
              />
            ) : (
              <LessonChip
                key={lesson.id}
                lesson={lesson}
                type="checkbox"
                name="lesson_ids"
                checked={values.lesson_ids.includes(lesson.id)}
                hidden={!visible[index]}
                language={languages[lesson.lang] ?? lesson.lang}
                onChange={(checked) =>
                  onTick(
                    checked
                      ? [...values.lesson_ids, lesson.id]
                      : values.lesson_ids.filter((ticked) => ticked !== lesson.id),
                  )
                }
              />
            ),
          )}
        </div>
        {anyVisible ? null : <p className="muted small">{t.noMatch}</p>}
        <FieldError id={errorId}>{error}</FieldError>
      </fieldset>
    </>
  );
}
