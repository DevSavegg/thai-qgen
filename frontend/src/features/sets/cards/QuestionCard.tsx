import { useState } from "react";
import { Link } from "react-router";
import type { Item } from "../../../api/types";
import { Disclosure } from "../../../components/Disclosure";
import { Icon } from "../../../components/Icon";
import { Spinner } from "../../../components/Spinner";
import { useT } from "../../../i18n";
import type { SetActions } from "../useSetActions";
import { itemBusyText, letter, type CardLabels } from "../text";
import { ChecksList, ChipToggle } from "./Checks";

/**
 * The located source of a question: the sentence marked inside its section, or the model's
 * evidence when it is not in the lesson.
 *
 * @param props.item the question
 * @return the source disclosure, or nothing for a scenario question without any source
 */
function SourceQuote({ item }: { item: Item }) {
  const t = useT().sets.card;
  if (item.scenario_id !== null && item.scenario_id !== undefined && !item.evidence_found && !item.evidence) {
    return null;
  }
  const slide = item.page !== null ? t.slide(item.page) : "";
  const open = item.verdict !== "passed" && !item.deleted;
  if (!item.evidence_found) {
    return (
      <Disclosure className="q-source" label={t.notFound + slide} defaultOpen={open}>
        <p className="field-hint">{t.notFoundHint}</p>
        <blockquote className="passage" lang={item.lang}>
          {item.evidence}
        </blockquote>
      </Disclosure>
    );
  }
  const sentence = item.source_sentence ?? item.evidence;
  const section = [
    t.section(item.chunk_index === null ? null : item.chunk_index + 1),
    item.heading,
    item.chunk_id ?? "?",
  ]
    .filter(Boolean)
    .join(" · ");
  return (
    <Disclosure className="q-source" label={t.source + slide} defaultOpen={open}>
      <blockquote className="passage" lang={item.lang}>
        {item.highlight ? (
          <>
            {item.highlight.before}
            <mark>{item.highlight.evidence}</mark>
            {item.highlight.after}
          </>
        ) : item.chunk_text ? (
          <>
            {sentence}
            <br />
            <br />
            {item.chunk_text}
          </>
        ) : (
          sentence
        )}
      </blockquote>
      <p className="field-hint">{section}</p>
    </Disclosure>
  );
}

/**
 * @param props.options the option texts
 * @param props.keys the key indices
 * @param props.trueFalse true to leave the letters out
 * @param props.lang the options' language
 * @param props.small true for the original's smaller rows
 * @return the options with the keys marked
 */
function Options({
  options,
  keys,
  trueFalse,
  lang,
  small = false,
}: {
  options: readonly string[];
  keys: readonly number[];
  trueFalse: boolean;
  lang: string;
  small?: boolean;
}) {
  const answer = useT().sets.card.theAnswer;
  return (
    <ol className={`q-options${small ? " small" : ""}`} lang={lang}>
      {options.map((option, index) => (
        <li className="q-option" key={index}>
          {trueFalse ? null : (
            <span className="q-letter" aria-hidden="true">
              {letter(index)}
            </span>
          )}
          <span className="q-text">{option}</span>
          {keys.includes(index) ? (
            <span className="q-key">
              <Icon name="check" label={answer} />
            </span>
          ) : null}
        </li>
      ))}
    </ol>
  );
}

/**
 * One question as the set page shows it: number, verdict chip with its checks,
 * tags, kept line, busy row, stem, options with the keys marked, rationale, scenario quote,
 * source, the generated original when edited, and the actions the server allows now.
 *
 * @param props.item the question
 * @param props.jobId the set id
 * @param props.labels labels from meta
 * @param props.actions the set page's actions
 * @return the card
 */
export function QuestionCard({
  item,
  jobId,
  labels,
  actions,
}: {
  item: Item;
  jobId: number;
  labels: CardLabels;
  actions: SetActions;
}) {
  const t = useT().sets;
  const [checksOpen, setChecksOpen] = useState(item.verdict !== "passed" && !item.deleted);
  const pending = actions.busyItems.has(item.item_id);
  const task = item.task ?? null;
  const busy = pending || task !== null;
  const allowed = busy ? null : item.actions;
  const verdict = labels.verdicts.find((entry) => entry.key === item.verdict);
  const checksId = `checks-${item.item_id}`;
  const stemId = `item-${item.item_id}-stem`;
  const trueFalse = item.type === "true_false";

  return (
    <article
      className={`q-card verdict-${item.verdict}${item.deleted ? " is-deleted" : ""}`}
      id={`item-${item.item_id}`}
      tabIndex={-1}
      aria-labelledby={stemId}
      aria-busy={busy}
      data-item={item.item_id}
    >
      <div className="q-head">
        <span className="q-num">{t.card.question(item.number)}</span>
        <ChipToggle
          tone={verdict?.tone ?? "plain"}
          label={verdict?.label ?? item.verdict}
          open={checksOpen}
          controls={checksId}
          onToggle={() => setChecksOpen((open) => !open)}
        />
        <span className="q-tags">
          {item.tags}
          {item.edited ? (
            <>
              {item.tags ? " · " : ""}
              <span className="edited-tag">
                <Icon name="edit" />
                {t.card.edited}
              </span>
            </>
          ) : null}
        </span>
      </div>

      {item.kept && !item.deleted ? (
        <p className="kept-line">
          <Icon name="check" />
          <span>{t.card.kept}</span>
          <button type="button" className="text-button" disabled={!allowed?.unkeep} onClick={() => actions.unkeep(item)}>
            {t.card.undoKeep}
          </button>
        </p>
      ) : null}

      <div className="q-checks" id={checksId} hidden={!checksOpen} aria-label={t.card.checksFor(item.number)}>
        <ChecksList
          checks={item.checks}
          labels={labels.checkLabels}
          order={labels.checkOrder}
          empty={t.card.noChecks}
          lang={item.lang}
        />
        {item.stale_checks ? <p className="field-hint">{t.card.stale}</p> : null}
        <p className="field-hint">
          {t.card.tune}
          <Link to={`/jobs/${jobId}/inspector#checks`}>{t.card.tuneLink}</Link>.
        </p>
      </div>

      {busy ? (
        <p className="q-busy" role="status">
          <Spinner />
          <span>{itemBusyText(t, item, task)}…</span>
        </p>
      ) : null}

      <p className="q-stem" id={stemId} lang={item.lang}>
        {item.stem}
      </p>
      {item.type === "multi" ? <p className="q-type-hint">{t.card.hintMulti}</p> : null}
      {trueFalse ? <p className="q-type-hint">{t.card.hintTrueFalse}</p> : null}
      <Options options={item.options} keys={item.answer_indices} trueFalse={trueFalse} lang={item.lang} />
      <p className="q-why">
        <span className="label">{t.card.why}</span>
        <span lang={item.lang}>{item.rationale}</span>
      </p>
      {item.evidence_scenario ? (
        <p className="q-why scenario-quote">
          <span className="label">{t.card.fromScenario}</span>
          <q lang={item.lang}>{item.evidence_scenario}</q>
        </p>
      ) : null}
      <SourceQuote item={item} />
      {item.edited && item.original ? (
        <Disclosure className="q-original" label={t.card.original}>
          <p className="q-stem small" lang={item.lang}>
            {item.original.stem}
          </p>
          <Options
            options={item.original.options}
            keys={item.original.answer_indices}
            trueFalse={trueFalse}
            lang={item.lang}
            small
          />
          <p className="q-why">
            <span className="label">{t.card.why}</span>
            <span lang={item.lang}>{item.original.rationale}</span>
          </p>
        </Disclosure>
      ) : null}

      <div className="q-actions">
        {item.deleted ? (
          <button type="button" className="text-button" disabled={!allowed?.restore} onClick={() => actions.restore(item)}>
            <Icon name="undo" />
            {t.card.actions.restore}
          </button>
        ) : (
          <>
            {allowed?.edit ? (
              <Link className="text-button" to={`/jobs/${jobId}/items/${item.item_id}/edit`}>
                <Icon name="edit" />
                {t.card.actions.edit}
              </Link>
            ) : (
              <span className="text-button" role="link" aria-disabled="true">
                <Icon name="edit" />
                {t.card.actions.edit}
              </span>
            )}
            <button
              type="button"
              className="text-button"
              disabled={!allowed?.regenerate}
              onClick={() => actions.regenerate(item)}
            >
              <Icon name="refresh" />
              {t.card.actions.regenerate}
            </button>
            <button type="button" className="text-button" disabled={!allowed?.delete} onClick={() => actions.remove(item)}>
              <Icon name="trash" />
              {t.card.actions.delete}
            </button>
            {item.edited ? (
              <button type="button" className="text-button" disabled={!allowed?.revert} onClick={() => actions.revert(item)}>
                <Icon name="undo" />
                {t.card.actions.revert}
              </button>
            ) : null}
            {item.verdict !== "passed" ? (
              <button type="button" className="text-button" disabled={!allowed?.keep} onClick={() => actions.keep(item)}>
                <Icon name="check" />
                {t.card.actions.keep}
              </button>
            ) : null}
            {item.verdict !== "passed" && !item.edited ? (
              <button
                type="button"
                className="text-button"
                title={t.card.actions.rerollTitle}
                disabled={!allowed?.reroll}
                onClick={() => actions.rerollItem(item)}
              >
                <Icon name="refresh" />
                {t.card.actions.reroll}
              </button>
            ) : null}
          </>
        )}
      </div>
    </article>
  );
}
