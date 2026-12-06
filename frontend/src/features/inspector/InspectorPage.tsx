import { useQuery } from "@tanstack/react-query";
import { useMemo, type ReactNode } from "react";
import { Link, useParams } from "react-router";
import { errorText, isApiError } from "../../api/errors";
import { howItWorksQuery } from "../../api/queries";
import type { HowItWorks, Tone } from "../../api/types";
import { Badge } from "../../components/Chip";
import { Facts, type Fact } from "../../components/Facts";
import { Icon } from "../../components/Icon";
import { Notice } from "../../components/Notice";
import { PageHead } from "../../components/PageHead";
import { PageLoading } from "../../components/PageLoading";
import { useT } from "../../i18n";
import { seconds, share, when } from "../../lib/format";
import { useDocumentTitle } from "../../lib/useDocumentTitle";
import { useHashScroll } from "../../lib/useHashScroll";
import { NotFoundPage } from "../../pages/NotFoundPage";
import { inspectorQuery, type Inspector, type PlanStage } from "./api";
import "./inspector.css";
import { ChecksSection } from "./parts/Checks";
import { HistorySection } from "./parts/History";
import { LessonJobSection } from "./parts/LessonJob";
import { RetrievalSection } from "./parts/Retrieval";
import { StagesSection } from "./parts/Stages";

/** The badge tone of each set status in the head. */
const STATUS_TONES: Record<string, Tone> = { done: "ok", failed: "bad", running: "warn" };

/** One section of the page: its anchor, heading and body. */
interface Section {
  id: string;
  title: string;
  body: ReactNode;
}

/**
 * How it works for one set (`/jobs/:jobId/inspector`): the summary, the stage timeline, the
 * checks and where to tune them, the library search of a topic set, every lesson job's plan,
 * calls and attempts, and the history of regenerations. Hash anchors (#summary, #stages,
 * #checks, #retrieval, #lesson-{id}, #history, #tune-{check}) scroll to their part.
 *
 * @return the page
 */
export function InspectorPage() {
  const t = useT();
  const { jobId = "" } = useParams();
  const id = Number(jobId);
  const valid = Number.isInteger(id) && id > 0;
  const inspector = useQuery({ ...inspectorQuery(id), enabled: valid });
  const how = useQuery(howItWorksQuery());
  useDocumentTitle(t.library.inspector.pageTitle(id));
  useHashScroll(Boolean(inspector.data && how.data));

  if (!valid || (isApiError(inspector.error) && inspector.error.status === 404)) {
    return <NotFoundPage what={t.library.inspector.notFound(jobId)} />;
  }
  const failed = inspector.error ?? how.error;
  if (failed) {
    return <Notice kind="error">{errorText(failed, t.common.errors.network)}</Notice>;
  }
  if (!inspector.data || !how.data) {
    return <PageLoading />;
  }
  return <InspectorBody id={id} inspector={inspector.data} how={how.data} />;
}

/**
 * @param props.id the set id
 * @param props.inspector the set's document
 * @param props.how the stages and where-to-tune hints
 * @return the head, the table of contents and every section
 */
function InspectorBody({ id, inspector, how }: { id: number; inspector: Inspector; how: HowItWorks }) {
  const t = useT().library.inspector;
  const stages = useMemo(() => new Map<number, PlanStage>(how.plan_stages.map((stage) => [stage.number, stage])), [how]);
  const lang = inspector.lang;
  const status = inspector.job.status;

  const sections: Section[] = [{ id: "summary", title: t.sections.summary, body: <Summary inspector={inspector} /> }];
  if (inspector.finished) {
    sections.push({ id: "stages", title: t.sections.stages, body: <StagesSection inspector={inspector} stages={stages} /> });
    sections.push({
      id: "checks",
      title: t.sections.checks,
      body: <ChecksSection inspector={inspector} jobId={id} lang={lang} hints={how.where_to_tune} stages={stages} />,
    });
    if (inspector.summary.kind === "topic" && inspector.retrieval) {
      sections.push({ id: "retrieval", title: t.sections.retrieval, body: <RetrievalSection retrieval={inspector.retrieval} /> });
    }
    const topic = inspector.summary.kind === "topic";
    for (const lesson of inspector.lessons) {
      sections.push({
        id: `lesson-${lesson.lesson_id}`,
        title: topic ? t.sections.lessonTopic(lesson.lesson_id) : t.sections.lessonJob,
        body: <LessonJobSection lesson={lesson} topic={topic} />,
      });
    }
  }
  sections.push({
    id: "history",
    title: t.sections.history,
    body: <HistorySection history={inspector.history} lang={lang} stages={stages} />,
  });

  return (
    <>
      <PageHead
        title={inspector.name}
        lang={lang}
        eyebrow={t.eyebrow(id)}
        crumbs={
          <Link className="back-link" to={`/jobs/${id}`}>
            <Icon name="back" />
            <span>{t.back}</span>
          </Link>
        }
        lede={
          <>
            {inspector.title} · {inspector.summary.setup} · <Badge tone={STATUS_TONES[status] ?? "plain"}>{status}</Badge>
          </>
        }
        actions={
          <a className="button quiet" href={`/api/jobs/${id}/result`}>
            <Icon name="file" />
            <span>{t.fullResult}</span>
          </a>
        }
      />
      <nav className="toc" aria-label={t.tocLabel}>
        <span className="toc-label">{t.tocLabel}</span>
        {sections.map((section) => (
          <a key={section.id} href={`#${section.id}`}>
            {section.title}
          </a>
        ))}
      </nav>
      {sections.map((section) => (
        <section key={section.id} id={section.id} className="inspector-section" aria-labelledby={`${section.id}-title`}>
          <h2 id={`${section.id}-title`} className="section-title">
            {section.title}
          </h2>
          {section.body}
        </section>
      ))}
    </>
  );
}

/**
 * @param value a count, or null when the job has no summary
 * @return it as text, or "-"
 */
function count(value: number | null): string {
  return value === null ? "-" : String(value);
}

/**
 * The summary: the job, its times and settings, its counts, how often the key is the longest
 * or shortest option, its time, and its errors.
 *
 * @param props.inspector the set's document
 * @return the section body
 */
function Summary({ inspector }: { inspector: Inspector }) {
  const t = useT().library.inspector.summary;
  const s = inspector.summary;
  const facts: Fact[] = [
    { term: t.job, value: t.jobValue(s.kind, inspector.job.id, s.status) },
    { term: t.times, value: `${when(s.created_at)} / ${when(s.started_at)} / ${when(s.finished_at)}` },
    { term: t.setup, value: s.setup },
    { term: t.embedder, value: s.embedder ?? t.none },
    { term: t.knobs, value: t.knobsValue(s.seed, s.repair_rounds, s.closed_book) },
  ];
  if (s.prompt_version !== null) {
    facts.push({ term: t.prompts, value: t.promptsValue(s.prompt_version, s.verifier_prompt_version ?? "-") });
  }
  if (s.n_requested !== null) {
    facts.push(
      { term: t.items, value: t.itemsValue(count(s.n_requested), count(s.n_planned), count(s.n_with_item)) },
      {
        term: t.passed,
        value: t.passedValue(count(s.n_passed), count(s.n_planned), count(s.n_passed_first_round), s.now_passed, s.now_all),
      },
      { term: t.keyCue, value: t.keyCueValue(share(s.key_longest_share), share(s.key_shortest_share)) },
      { term: t.jobTime, value: seconds(s.seconds) },
    );
    if (s.n_unverified) {
      facts.push({ term: t.unverified, value: t.unverifiedValue(s.n_unverified) });
    }
  }
  const running = s.status !== "done" && s.status !== "failed";
  return (
    <>
      <Facts facts={facts} />
      {inspector.errors.length ? (
        <div className="errors">
          <h3>{t.errors}</h3>
          <ul>
            {inspector.errors.map((error, index) => (
              <li key={index}>{error}</li>
            ))}
          </ul>
        </div>
      ) : null}
      {running ? <p className="note">{t.notFinished}</p> : null}
    </>
  );
}
