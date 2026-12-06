import { useQuery } from "@tanstack/react-query";
import { Link } from "react-router";
import { errorText } from "../../../api/errors";
import { EmptyState } from "../../../components/EmptyState";
import { Icon } from "../../../components/Icon";
import { Notice } from "../../../components/Notice";
import { PageHead } from "../../../components/PageHead";
import { PageLoading } from "../../../components/PageLoading";
import { useT } from "../../../i18n";
import { useDocumentTitle } from "../../../lib/useDocumentTitle";
import { usePoll } from "../../../lib/usePoll";
import { setListQuery } from "../api";
import "../library.css";
import { JobRows } from "./JobRowCard";

/**
 * Question sets (`/jobs`): every set, newest first, with its status. While a set is waiting or
 * running the list refreshes with back-off, so its percentage moves.
 *
 * @return the page
 */
export function SetsListPage() {
  const t = useT();
  const s = t.library.sets;
  useDocumentTitle(s.title);
  const sets = useQuery(setListQuery());
  const rows = sets.data?.items ?? [];
  const live = rows.some((row) => row.status === "queued" || row.status === "running");
  usePoll(
    async () => {
      const result = await sets.refetch();
      return (result.data?.items ?? []).some((row) => row.status === "queued" || row.status === "running");
    },
    { active: live },
  );

  return (
    <>
      <PageHead
        title={s.title}
        actions={
          rows.length ? (
            <Link className="button primary" to="/">
              <Icon name="plus" />
              <span>{s.newSet}</span>
            </Link>
          ) : null
        }
      />
      {sets.isPending ? <PageLoading /> : null}
      {sets.isError ? <Notice kind="error">{errorText(sets.error, t.common.errors.network)}</Notice> : null}
      {sets.data && rows.length ? <JobRows rows={rows} label={s.listLabel} /> : null}
      {sets.data && !rows.length ? (
        <EmptyState
          title={s.emptyTitle}
          text={s.emptyText}
          actions={
            <Link className="button" to="/">
              {s.emptyAction}
            </Link>
          }
        />
      ) : null}
    </>
  );
}
