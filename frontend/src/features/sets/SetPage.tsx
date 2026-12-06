import { useQuery } from "@tanstack/react-query";
import { Link, useParams, useSearchParams } from "react-router";
import { isApiError } from "../../api/errors";
import { metaQuery } from "../../api/queries";
import type { ShowFilter, SetView } from "../../api/types";
import { Disclosure } from "../../components/Disclosure";
import { EmptyState } from "../../components/EmptyState";
import { Icon } from "../../components/Icon";
import { Notice } from "../../components/Notice";
import { PageHead } from "../../components/PageHead";
import { PageLoading } from "../../components/PageLoading";
import { StatusChip } from "../../components/StatusChip";
import { Day } from "../../components/Time";
import { useT } from "../../i18n";
import { duration } from "../../lib/format";
import { useDocumentTitle } from "../../lib/useDocumentTitle";
import { useHashScroll } from "../../lib/useHashScroll";
import { useJobStream } from "../../lib/useJobStream";
import { NotFoundPage } from "../../pages/NotFoundPage";
import { FILTERS, setViewQuery, toFilter } from "./api";
import { QuestionCard } from "./cards/QuestionCard";
import { ExportMenu } from "./exports/ExportMenu";
import { FailedPanel, ProgressPanel, RetryButton } from "./parts/StatusPanels";
import { RerollPanel, useRerollEndToast } from "./reroll/RerollPanel";
import { ScenarioGroup } from "./scenarios/ScenarioCard";
import { PracticeSharePanel } from "./share/PracticeSharePanel";
import { cardLabels, eyebrowText, itemsOf, type CardLabels } from "./text";
import { useSetActions, type SetActions } from "./useSetActions";
import "./sets.css";

/**
 * @param props.view the set view
 * @param props.show the filter in effect
 * @param props.filterLabels filter words from meta
 * @return the filter tabs with their counts
 */
function FilterTabs({ view, show, filterLabels }: { view: SetView; show: ShowFilter; filterLabels: Record<string, string> }) {
  const t = useT().sets.done;
  const counts: Record<ShowFilter, number> = {
    all: view.counts.all,
    passed: view.counts.passed,
    failed: view.counts.failed,
  };
  return (
    <nav className="tabs" aria-label={t.filterLabel}>
      {FILTERS.map((filter) => (
        <Link
          key={filter}
          className="tab"
          to={filter === "all" ? `/jobs/${view.job.id}` : `/jobs/${view.job.id}?show=${filter}`}
          aria-current={filter === show ? "page" : undefined}
        >
          <span>{filterLabels[filter] ?? t.filters[filter]}</span>
          <span className="count">{counts[filter]}</span>
        </Link>
      ))}
    </nav>
  );
}

/**
 * The question cards for the filter: grouped under their scenarios in a scenario set, then
 * the questions without one.
 *
 * @param props.view the set view
 * @param props.labels labels from meta
 * @param props.actions the set page's actions
 * @return the cards
 */
function Cards({ view, labels, actions }: { view: SetView; labels: CardLabels; actions: SetActions }) {
  const jobId = view.job.id;
  if (view.question_style !== "scenario") {
    return (
      <div className="q-list">
        {view.items.map((item) => (
          <QuestionCard key={item.item_id} item={item} jobId={jobId} labels={labels} actions={actions} />
        ))}
      </div>
    );
  }
  const scenarioIds = new Set(view.scenarios.map((scenario) => scenario.id));
  const loose = view.items.filter((item) => item.scenario_id === null || item.scenario_id === undefined || !scenarioIds.has(item.scenario_id));
  return (
    <div className="scenario-list">
      {view.scenarios.map((scenario) => {
        const items = itemsOf(view, scenario);
        return items.length ? (
          <ScenarioGroup
            key={scenario.id}
            scenario={scenario}
            items={items}
            jobId={jobId}
            labels={labels}
            actions={actions}
          />
        ) : null;
      })}
      {loose.length ? (
        <div className="q-list">
          {loose.map((item) => (
            <QuestionCard key={item.item_id} item={item} jobId={jobId} labels={labels} actions={actions} />
          ))}
        </div>
      ) : null}
    </div>
  );
}

/**
 * The results of a finished set: result line, notes, reroll start, job errors,
 * toolbar, cards, empty states and the deleted questions.
 *
 * @param props.view the set view
 * @param props.show the filter in effect
 * @param props.actions the set page's actions
 * @param props.rerollRunning true while a reroll runs
 * @return the region
 */
function DoneRegion({
  view,
  show,
  actions,
  rerollRunning,
}: {
  view: SetView;
  show: ShowFilter;
  actions: SetActions;
  rerollRunning: boolean;
}) {
  const t = useT().sets.done;
  const meta = useQuery(metaQuery()).data;
  const labels = cardLabels(meta);
  const filterLabels = meta?.filter_labels ?? t.filters;
  const jobId = view.job.id;
  const hasQuestions = view.counts.all + view.counts.deleted > 0;
  const spread = [view.note, view.key_spread ? `${view.key_spread}.` : null].filter(Boolean).join(" ");

  return (
    <div data-region="set">
      {view.result_line ? (
        <p className="result-line">
          <strong>{t.result(view.result_line.passed, view.result_line.all)}</strong>
          {t.resultTail}
          {view.result_line.seconds !== null ? `, ${duration(view.result_line.seconds)}` : ""}
          {view.result_line.deleted ? t.resultDeleted(view.result_line.deleted) : ""}.
        </p>
      ) : null}
      {spread ? <p className="key-spread field-hint">{spread}</p> : null}
      {view.question_language_note ? <p className="field-hint">{view.question_language_note}</p> : null}
      {view.can_reroll && !rerollRunning ? (
        <div className="reroll-start">
          <button type="button" className="button quiet" disabled={actions.startingReroll} onClick={actions.rerollAll}>
            <Icon name="refresh" />
            <span>{t.rerollStart}</span>
          </button>
          <span className="field-hint">{t.rerollHint}</span>
        </div>
      ) : null}
      {view.job_errors.length ? (
        <Notice kind="error">
          <p>
            {t.jobErrors(view.job_errors.length)}
            <Link to={`/jobs/${jobId}/inspector#summary`}>{t.jobErrorsLink}</Link>
          </p>
          <ul>
            {view.job_errors.slice(0, 3).map((error, index) => (
              <li key={index}>{error}</li>
            ))}
          </ul>
        </Notice>
      ) : null}
      {hasQuestions ? (
        <div className="toolbar">
          <FilterTabs view={view} show={show} filterLabels={filterLabels} />
          <div className="toolbar-actions">
            <Link className="button quiet" to={`/jobs/${jobId}/inspector`}>
              <Icon name="compass" />
              <span>{t.howItWorks}</span>
            </Link>
            <ExportMenu
              jobId={jobId}
              show={show}
              shown={view.items.length}
              filterLabel={filterLabels[show] ?? t.filters[show]}
              formats={meta?.export_formats ?? []}
            />
          </div>
        </div>
      ) : null}
      {view.items.length ? (
        <Cards view={view} labels={labels} actions={actions} />
      ) : view.counts.all > 0 ? (
        <EmptyState
          title={t.emptyTitle}
          text={show === "failed" ? t.emptyFailed : t.emptyOther}
          actions={
            <Link className="button" to={`/jobs/${jobId}`}>
              {t.showAll}
            </Link>
          }
        />
      ) : (
        <EmptyState
          title={t.noneTitle}
          text={t.noneText}
          actions={
            <>
              {view.retry ? <RetryButton retry={view.retry} /> : null}
              <Link className="button quiet" to={`/jobs/${jobId}/inspector`}>
                {t.howItWorks}
              </Link>
            </>
          }
        />
      )}
      {view.deleted.length ? (
        <Disclosure className="deleted-list" label={t.deleted(view.deleted.length)}>
          <div className="q-list">
            {view.deleted.map((item) => (
              <QuestionCard key={item.item_id} item={item} jobId={jobId} labels={labels} actions={actions} />
            ))}
          </div>
        </Disclosure>
      ) : null}
    </div>
  );
}

/**
 * The question set page: the head in every state, the progress panel while queued
 * or running (followed live), the failed notice, or the results with their cards, the reroll
 * panel and the practice link.
 *
 * @return the page
 */
export function SetPage() {
  const t = useT().sets;
  const params = useParams();
  const [search] = useSearchParams();
  const id = Number(params.jobId);
  if (!Number.isInteger(id) || id <= 0) {
    return <NotFoundPage what={t.set.notFound(params.jobId ?? "")} />;
  }
  return <SetPageBody id={id} show={toFilter(search.get("show"))} />;
}

/**
 * @param props.id the set id
 * @param props.show the filter in effect
 * @return the page for a valid id
 */
function SetPageBody({ id, show }: { id: number; show: ShowFilter }) {
  const t = useT().sets;
  const { job } = useJobStream(id);
  const query = useQuery(setViewQuery(id, show));
  const view = query.data;
  const actions = useSetActions(id, view);
  const reroll = job?.reroll ?? view?.reroll ?? null;
  useRerollEndToast(reroll);
  useDocumentTitle(view?.name);
  useHashScroll(Boolean(view));

  if (query.isPending) {
    return <PageLoading />;
  }
  if (query.isError) {
    if (isApiError(query.error) && query.error.status === 404) {
      return <NotFoundPage what={t.set.notFound(String(id))} />;
    }
    return <Notice kind="error">{isApiError(query.error) ? query.error.detail : t.set.loadFailed}</Notice>;
  }
  const current = query.data;
  const status = current.job.status;
  const rerollRunning = Boolean(reroll?.running);

  return (
    <>
      <PageHead
        crumbs={
          <Link className="back-link" to="/jobs">
            <Icon name="back" />
            {t.set.back}
          </Link>
        }
        eyebrow={eyebrowText(t, current)}
        title={current.name}
        lang={current.lang}
        lede={
          <span className="set-meta">
            <span className="meta-item">{current.setup_name}</span>
            {" · "}
            <span className="meta-item">{t.set.askedFor(current.n_asked)}</span>
            {" · "}
            <span className="meta-item">{current.types_label}</span>
            {" · "}
            <span className="meta-item">
              <Day value={current.job.created_at} />
            </span>
            <StatusChip status={job?.status ?? status} />
          </span>
        }
      />
      {current.task_errors.map((error, index) => (
        <Notice kind="error" key={index}>
          {error}
        </Notice>
      ))}
      {status === "queued" || status === "running" ? (
        <ProgressPanel view={current} job={job} />
      ) : (
        <>
          {status === "failed" ? <FailedPanel view={current} /> : null}
          {rerollRunning && reroll ? (
            <RerollPanel reroll={reroll} stopping={actions.stoppingReroll} onStop={actions.stopReroll} />
          ) : null}
          {status === "done" || current.counts.all + current.counts.deleted > 0 ? (
            <DoneRegion view={current} show={show} actions={actions} rerollRunning={rerollRunning} />
          ) : null}
          <PracticeSharePanel jobId={id} share={current.practice} />
        </>
      )}
    </>
  );
}
