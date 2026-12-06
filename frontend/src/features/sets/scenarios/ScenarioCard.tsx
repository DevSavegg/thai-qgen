import { useState } from "react";
import { Link } from "react-router";
import type { Item, Scenario } from "../../../api/types";
import { Disclosure } from "../../../components/Disclosure";
import { Icon } from "../../../components/Icon";
import { Spinner } from "../../../components/Spinner";
import { useT } from "../../../i18n";
import { ChecksList, ChipToggle } from "../cards/Checks";
import { QuestionCard } from "../cards/QuestionCard";
import { paragraphs, scenarioBusyText, type CardLabels } from "../text";
import type { SetActions } from "../useSetActions";

/**
 * One scenario of a scenario set: number, status chip with its checks, title,
 * paragraphs, where it was drawn from, which questions refer to it, the generated original
 * when edited, and its two actions.
 *
 * @param props.scenario the scenario
 * @param props.jobId the set id
 * @param props.labels labels from meta
 * @param props.actions the set page's actions
 * @return the card
 */
export function ScenarioCard({
  scenario,
  jobId,
  labels,
  actions,
}: {
  scenario: Scenario;
  jobId: number;
  labels: CardLabels;
  actions: SetActions;
}) {
  const t = useT().sets;
  const review = scenario.status !== "ok";
  const [checksOpen, setChecksOpen] = useState(review);
  const task = scenario.task ?? null;
  const busy = task !== null || actions.busyScenarios.has(scenario.id);
  const checksId = `scenario-checks-${scenario.id}`;
  const titleId = `scenario-${scenario.id}-title`;

  return (
    <article className="scenario-card" id={`scenario-${scenario.id}`} tabIndex={-1} aria-labelledby={titleId}>
      <div className="q-head">
        <span className="q-num">{t.scenario.title(scenario.number)}</span>
        <ChipToggle
          tone={review ? "warn" : "ok"}
          label={review ? t.scenario.review : t.scenario.passed}
          open={checksOpen}
          controls={checksId}
          onToggle={() => setChecksOpen((open) => !open)}
        />
        {scenario.edited ? (
          <span className="q-tags">
            <span className="edited-tag">
              <Icon name="edit" />
              {t.card.edited}
            </span>
          </span>
        ) : null}
      </div>
      <div className="q-checks" id={checksId} hidden={!checksOpen} aria-label={t.scenario.checksFor(scenario.number)}>
        <ChecksList
          checks={scenario.checks}
          labels={labels.checkLabels}
          order={labels.scenarioCheckOrder}
          empty={t.card.noScenarioChecks}
          lang={scenario.lang}
        />
      </div>
      {busy ? (
        <p className="q-busy" role="status">
          <Spinner />
          <span>{scenarioBusyText(t, task)}…</span>
        </p>
      ) : null}
      <h3 className="scenario-title" id={titleId} lang={scenario.lang}>
        {scenario.title}
      </h3>
      <div className="scenario-text">
        {paragraphs(scenario.text).map((paragraph, index) => (
          <p key={index} lang={scenario.lang}>
            {paragraph}
          </p>
        ))}
      </div>
      {scenario.source === "lesson" ? (
        <p className="scenario-note">
          {t.scenario.drawn}
          {scenario.chunk_indexes.length ? t.scenario.drawnSections(scenario.chunk_indexes.map((k) => k + 1)) : ""}
          {t.scenario.drawnTail}
        </p>
      ) : null}
      {scenario.numbers_phrase ? (
        <p className="scenario-refer">
          {t.scenario.refers(scenario.numbers_phrase, scenario.item_numbers.length !== 1)}
        </p>
      ) : null}
      {scenario.edited && scenario.original ? (
        <Disclosure className="q-original" label={t.card.original}>
          <p className="scenario-title" lang={scenario.lang}>
            {scenario.original.title}
          </p>
          <div className="scenario-text">
            {paragraphs(scenario.original.text).map((paragraph, index) => (
              <p key={index} lang={scenario.lang}>
                {paragraph}
              </p>
            ))}
          </div>
        </Disclosure>
      ) : null}
      <div className="q-actions">
        {busy ? (
          <span className="text-button" role="link" aria-disabled="true">
            <Icon name="edit" />
            {t.scenario.edit}
          </span>
        ) : (
          <Link className="text-button" to={`/jobs/${jobId}/scenarios/${scenario.id}/edit`}>
            <Icon name="edit" />
            {t.scenario.edit}
          </Link>
        )}
        <button
          type="button"
          className="text-button"
          disabled={busy}
          onClick={() => actions.regenerateScenario(scenario)}
        >
          <Icon name="refresh" />
          {t.scenario.regenerate}
        </button>
      </div>
    </article>
  );
}

/**
 * A scenario with the questions shown under the filter that refer to it.
 *
 * @param props.scenario the scenario
 * @param props.items its shown questions
 * @param props.jobId the set id
 * @param props.labels labels from meta
 * @param props.actions the set page's actions
 * @return the group
 */
export function ScenarioGroup({
  scenario,
  items,
  jobId,
  labels,
  actions,
}: {
  scenario: Scenario;
  items: Item[];
  jobId: number;
  labels: CardLabels;
  actions: SetActions;
}) {
  return (
    <section className="scenario-group" aria-labelledby={`scenario-${scenario.id}-title`}>
      <ScenarioCard scenario={scenario} jobId={jobId} labels={labels} actions={actions} />
      <div className="scenario-questions q-list">
        {items.map((item) => (
          <QuestionCard key={item.item_id} item={item} jobId={jobId} labels={labels} actions={actions} />
        ))}
      </div>
    </section>
  );
}
