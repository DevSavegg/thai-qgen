import { useQuery } from "@tanstack/react-query";
import { Link } from "react-router";
import { errorText } from "../../api/errors";
import { howItWorksQuery } from "../../api/queries";
import { EmptyState } from "../../components/EmptyState";
import { Notice } from "../../components/Notice";
import { PageHead } from "../../components/PageHead";
import { PageLoading } from "../../components/PageLoading";
import { RowCard, RowList } from "../../components/RowCard";
import { StatusChip } from "../../components/StatusChip";
import { Day } from "../../components/Time";
import { useT } from "../../i18n";
import { useDocumentTitle } from "../../lib/useDocumentTitle";
import { setListQuery } from "../library/api";
import { setTitle } from "../library/sets-list/JobRowCard";
import "./inspector.css";

/** How many finished sets the page offers. */
const SETS_SHOWN = 20;

/**
 * How it works (`/how-it-works`): the latest finished sets, each linking to its own How it
 * works page, then the pipeline's stages with what measures them and what to tune.
 *
 * @return the page
 */
export function HowItWorksPage() {
  const t = useT();
  const h = t.library.how;
  useDocumentTitle(h.title);
  const how = useQuery(howItWorksQuery());
  const sets = useQuery(setListQuery({ limit: SETS_SHOWN, status: ["done", "failed"] }));
  const failed = how.error ?? sets.error;
  const rows = sets.data?.items ?? [];

  return (
    <>
      <PageHead title={h.title} eyebrow={h.eyebrow} lede={h.lede} />
      {failed ? <Notice kind="error">{errorText(failed, t.common.errors.network)}</Notice> : null}
      <section aria-labelledby="how-sets-title">
        <h2 id="how-sets-title" className="section-title">
          {h.setsTitle}
        </h2>
        {sets.isPending ? <PageLoading /> : null}
        {sets.data && rows.length ? (
          <RowList label={h.setsTitle}>
            {rows.map((row) => (
              <RowCard
                key={row.id}
                title={setTitle(row, t.library.sets)}
                to={`/jobs/${row.id}/inspector`}
                titleLang={row.lang}
                meta={
                  <>
                    {row.setup_name} · <Day value={row.created_at} />
                  </>
                }
                actions={<StatusChip status={row.status} progress={row.progress} withProgress />}
              />
            ))}
          </RowList>
        ) : null}
        {sets.data && !rows.length ? (
          <EmptyState
            title={h.emptyTitle}
            text={h.emptyText}
            actions={
              <Link className="button" to="/">
                {h.emptyAction}
              </Link>
            }
          />
        ) : null}
      </section>
      {how.data ? (
        <section aria-labelledby="how-stages-title">
          <h2 id="how-stages-title" className="section-title">
            {h.stagesTitle(how.data.plan_stages.length)}
          </h2>
          <ol className="stage-grid">
            {how.data.plan_stages.map((stage) => (
              <li className="stage-card" key={stage.number}>
                <h3>
                  <span className="stage-num">{stage.number}</span>
                  {stage.name}
                </h3>
                <dl>
                  <dt>{h.measuredBy}</dt>
                  <dd>{stage.measured_by}</dd>
                  <dt>{h.ifWrong}</dt>
                  <dd>{stage.if_wrong}</dd>
                  <dt>{h.ifSlow}</dt>
                  <dd>{stage.if_slow}</dd>
                </dl>
              </li>
            ))}
          </ol>
        </section>
      ) : how.isPending ? (
        <PageLoading />
      ) : null}
    </>
  );
}
