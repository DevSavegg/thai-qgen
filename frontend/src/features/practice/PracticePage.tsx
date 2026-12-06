import { queryOptions, useQuery, type UseQueryResult } from "@tanstack/react-query";
import { useEffect, useMemo, useRef, useState } from "react";
import { Link, useParams } from "react-router";
import { api } from "../../api/client";
import { isApiError } from "../../api/errors";
import { keys } from "../../api/keys";
import type { Practice } from "../../api/types";
import { EmptyState } from "../../components/EmptyState";
import { Notice } from "../../components/Notice";
import { PageHead } from "../../components/PageHead";
import { PageLoading } from "../../components/PageLoading";
import { SegmentedControl } from "../../components/SegmentedControl";
import { useT } from "../../i18n";
import { useDocumentTitle } from "../../lib/useDocumentTitle";
import { groupQuestions, isRight, lines } from "./practice";
import { PracticeQuestion } from "./parts/PracticeQuestion";
import "./practice.css";

/** How the questions are answered. */
type Mode = "one" | "all";

/**
 * @param value a body openapi-fetch returned for a 2xx reply
 * @return it, typed as present
 */
function body<T>(value: T | undefined): T {
  return value as T;
}

/**
 * @param token the practice link's token
 * @return the shared set, fetched once (no retry: 404 and 429 are answers)
 */
const practiceQuery = (token: string) =>
  queryOptions({
    queryKey: keys.practice(token),
    queryFn: async ({ signal }) =>
      body((await api.GET("/api/practice/{token}", { params: { path: { token } }, signal })).data),
    staleTime: Infinity,
    retry: false,
  });

/**
 * @param jobId the set id
 * @return what students would see, for the set's owner
 */
const previewQuery = (jobId: number) =>
  queryOptions({
    queryKey: keys.practicePreview(jobId),
    queryFn: async ({ signal }) =>
      body((await api.GET("/api/jobs/{job_id}/practice", { params: { path: { job_id: jobId } }, signal })).data),
    staleTime: Infinity,
    retry: false,
  });

/**
 * The practice itself: mode switch, questions grouped under their scenarios,
 * checking in the browser, score and Start again.
 *
 * @param props.practice the shared set
 * @return the page content
 */
function PracticeRun({ practice }: { practice: Practice }) {
  const t = useT().sets.practice;
  const questions = practice.questions;
  const total = questions.length;
  const groups = useMemo(() => groupQuestions(questions, practice.scenarios), [questions, practice.scenarios]);
  const [mode, setMode] = useState<Mode>("one");
  const [current, setCurrent] = useState(0);
  const [chosen, setChosen] = useState<Record<number, number[]>>({});
  const [checked, setChecked] = useState<Record<number, boolean>>({});
  const [askFirst, setAskFirst] = useState<Record<number, boolean>>({});
  const [unanswered, setUnanswered] = useState<number | null>(null);
  const focusNext = useRef<number | null>(null);
  useDocumentTitle(t.pageTitle(practice.name));

  useEffect(() => {
    if (focusNext.current === null) {
      return;
    }
    const index = focusNext.current;
    focusNext.current = null;
    document.querySelector<HTMLInputElement>(`[data-index="${index}"] input`)?.focus();
  });

  const done = Object.values(checked).filter(Boolean).length;
  const right = questions.filter((question, index) => checked[index] && isRight(chosen[index] ?? [], question.answers)).length;

  const check = (index: number) => {
    if (!(chosen[index] ?? []).length) {
      setAskFirst((state) => ({ ...state, [index]: true }));
      return;
    }
    setAskFirst((state) => ({ ...state, [index]: false }));
    setChecked((state) => ({ ...state, [index]: true }));
  };

  const checkAll = () => {
    const next = { ...checked };
    let missing = 0;
    questions.forEach((_, index) => {
      if (next[index]) {
        return;
      }
      if ((chosen[index] ?? []).length) {
        next[index] = true;
      } else {
        missing += 1;
      }
    });
    setChecked(next);
    setAskFirst({});
    setUnanswered(missing);
  };

  const goTo = (index: number) => {
    focusNext.current = index;
    setCurrent(index);
  };

  const switchMode = (next: Mode) => {
    setMode(next);
    const firstOpen = questions.findIndex((_, index) => !checked[index]);
    if (firstOpen >= 0) {
      setCurrent(firstOpen);
    }
  };

  const startAgain = () => {
    setChosen({});
    setChecked({});
    setAskFirst({});
    setUnanswered(null);
    goTo(0);
  };

  const currentGroup = groups.find((group) => group.indices.includes(current));
  const score =
    done > 0
      ? t.score(right, done) + (done === total ? t.every : t.soFar) + (unanswered ? t.notAnswered(unanswered) : "")
      : "";

  return (
    <>
      <SegmentedControl<Mode>
        name="practice-mode"
        legend={t.modeLegend}
        legendHidden
        value={mode}
        onChange={switchMode}
        options={[
          { value: "one", label: t.oneAtATime },
          { value: "all", label: t.allAtOnce },
        ]}
      />
      <ol className="practice-groups">
        {groups.map((group, at) => (
          <li className="practice-group" key={at} hidden={mode === "one" && group !== currentGroup}>
            {group.scenario ? (
              <div className="panel practice-scenario">
                <p className="eyebrow">{t.scenario(group.scenario.number)}</p>
                <h2 className="scenario-title" lang={group.scenario.lang}>
                  {group.scenario.title}
                </h2>
                {lines(group.scenario.text).map((line, index) => (
                  <p key={index} lang={group.scenario?.lang}>
                    {line}
                  </p>
                ))}
              </div>
            ) : null}
            <ol className="practice-list">
              {group.indices.map((index) => (
                <PracticeQuestion
                  key={index}
                  question={questions[index]}
                  index={index}
                  chosen={chosen[index] ?? []}
                  checked={Boolean(checked[index])}
                  askFirst={Boolean(askFirst[index])}
                  hidden={mode === "one" && index !== current}
                  showNext={mode === "one" && Boolean(checked[index]) && index < total - 1}
                  onPick={(picks) => {
                    setChosen((state) => ({ ...state, [index]: picks }));
                    setAskFirst((state) => ({ ...state, [index]: false }));
                  }}
                  onCheck={() => check(index)}
                  onNext={() => goTo(index + 1)}
                />
              ))}
            </ol>
          </li>
        ))}
      </ol>
      <div className="practice-foot">
        {mode === "all" ? (
          <button type="button" className="button primary" onClick={checkAll}>
            {t.checkAll}
          </button>
        ) : null}
        <p className="practice-score" role="status">
          {score}
        </p>
        <button type="button" className="button quiet" onClick={startAgain}>
          {t.startAgain}
        </button>
      </div>
    </>
  );
}

/**
 * The page around a practice run: preview notice, head, and the run; or the sentence for a
 * link that does not work, a busy link, or nothing to practise.
 *
 * @param props.query the practice query's state
 * @param props.preview true for the owner's preview
 * @return the page
 */
function PracticeView({
  query,
  preview,
}: {
  query: UseQueryResult<Practice>;
  preview: boolean;
}) {
  const t = useT().sets.practice;
  const crash = useT().common.errors;
  useDocumentTitle(query.data ? null : t.loadingTitle);
  if (query.isPending) {
    return <PageLoading />;
  }
  if (query.isError) {
    const status = isApiError(query.error) ? query.error.status : 0;
    if (status === 429) {
      return <EmptyState title={t.busyTitle} text={t.busyText} />;
    }
    if (status === 404) {
      return preview ? (
        <EmptyState title={t.nothingTitle} text={t.nothingText} />
      ) : (
        <EmptyState title={t.deadTitle} text={t.deadText} />
      );
    }
    return <EmptyState title={t.failedTitle} text={isApiError(query.error) ? query.error.detail : crash.network} />;
  }
  const practice = query.data;
  return (
    <>
      {preview && practice.job_id !== null ? (
        <Notice kind="info">
          {t.previewNotice}
          <Link to={`/jobs/${practice.job_id}`}>{t.previewBack}</Link>.
        </Notice>
      ) : null}
      <PageHead
        eyebrow={t.eyebrow}
        title={practice.name}
        lang={practice.lang}
        lede={t.lede(practice.questions.length)}
      />
      <PracticeRun practice={practice} />
    </>
  );
}

/**
 * The public practice page, `/p/:token`; no account needed.
 *
 * @return the page
 */
export function PracticePage() {
  const token = useParams().token ?? "";
  const query = useQuery(practiceQuery(token));
  return <PracticeView query={query} preview={false} />;
}

/**
 * The owner's preview of the practice page, `/jobs/:jobId/practice`.
 *
 * @return the page
 */
export function PracticePreviewPage() {
  const id = Number(useParams().jobId);
  const query = useQuery({ ...previewQuery(id), enabled: Number.isInteger(id) && id > 0 });
  return <PracticeView query={query} preview />;
}
