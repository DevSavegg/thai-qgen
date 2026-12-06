import type { components } from "../../../api/types";
import { useT } from "../../../i18n";
import { isRight } from "../practice";

type Question = components["schemas"]["PracticeQuestion"];

/**
 * One practice question: the stem as a fieldset legend, the options as radios
 * (checkboxes for select-all), Check, and after checking the verdict, the keys, why, and the
 * lesson sentence. Nothing about the answer shows before the student checks.
 *
 * @param props.question the question
 * @param props.index its 0-based place in the set
 * @param props.chosen the options picked so far
 * @param props.checked true once checked
 * @param props.askFirst true after Check with nothing picked
 * @param props.hidden true when another question is current in one-at-a-time mode
 * @param props.showNext true when Next question applies
 * @param props.onPick called with the new picks
 * @param props.onCheck checks this question
 * @param props.onNext moves to the next question
 * @return the question card
 */
export function PracticeQuestion({
  question,
  index,
  chosen,
  checked,
  askFirst,
  hidden,
  showNext,
  onPick,
  onCheck,
  onNext,
}: {
  question: Question;
  index: number;
  chosen: readonly number[];
  checked: boolean;
  askFirst: boolean;
  hidden: boolean;
  showNext: boolean;
  onPick: (chosen: number[]) => void;
  onCheck: () => void;
  onNext: () => void;
}) {
  const t = useT().sets.practice;
  const multi = question.type === "multi";
  const right = checked && isRight(chosen, question.answers);
  const name = `practice-${index}`;

  const pick = (option: number, on: boolean) => {
    if (multi) {
      onPick(on ? [...new Set([...chosen, option])] : chosen.filter((entry) => entry !== option));
    } else {
      onPick([option]);
    }
  };

  return (
    <li className="practice-q panel" id={`question-${question.number}`} hidden={hidden} data-index={index}>
      <fieldset className="practice-fieldset">
        <legend>
          {question.number}. <span lang={question.lang}>{question.stem}</span>
        </legend>
        <p className="field-hint">{question.hint}</p>
        <div className="practice-options">
          {question.options.map((option, at) => {
            const isKey = checked && question.answers.includes(at);
            const isWrong = checked && chosen.includes(at) && !question.answers.includes(at);
            return (
              <label
                key={at}
                className={`practice-option${isKey ? " is-key" : ""}${isWrong ? " is-wrong" : ""}`}
                lang={question.lang}
              >
                <input
                  type={multi ? "checkbox" : "radio"}
                  name={name}
                  value={at}
                  checked={chosen.includes(at)}
                  disabled={checked}
                  onChange={(event) => pick(at, event.target.checked)}
                />
                <span>{option}</span>
              </label>
            );
          })}
        </div>
      </fieldset>
      <div className="practice-feedback" role="status" aria-live="polite" data-result={checked ? (right ? "right" : "wrong") : undefined}>
        {checked ? (
          <>
            <p className="practice-verdict">{right ? t.right : t.wrong}</p>
            <p>
              <strong>{question.keys.length > 1 ? t.theAnswers : t.theAnswer}</strong>
              <span lang={question.lang}>{question.keys.join("; ")}</span>
            </p>
            <p lang={question.lang}>{question.rationale}</p>
            {question.source ? (
              <blockquote className="practice-source">
                {t.fromLesson}
                <q lang={question.lang}>{question.source}</q>
              </blockquote>
            ) : null}
          </>
        ) : askFirst ? (
          <p>{t.chooseFirst}</p>
        ) : null}
      </div>
      <div className="practice-actions">
        {checked ? null : (
          <button type="button" className="button" onClick={onCheck}>
            {t.check}
          </button>
        )}
        {showNext ? (
          <button type="button" className="button quiet" onClick={onNext}>
            {t.next}
          </button>
        ) : null}
      </div>
    </li>
  );
}
