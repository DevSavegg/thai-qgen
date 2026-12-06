import { useQuery } from "@tanstack/react-query";
import { Link } from "react-router";
import { jobsQuery } from "../api/queries";
import type { JobState } from "../api/types";
import { Icon, type IconName } from "../components/Icon";
import { useT } from "../i18n";

/** How many sets Recent lists. */
export const SIDEBAR_RECENT = 5;

const STATUS_ICON: Record<JobState, IconName> = { done: "check", failed: "cross", running: "clock", queued: "clock" };

/**
 * The sidebar's Recent list: the newest question sets, each with a status icon that has its
 * own label ("Question set 12, done"), the current set marked. Nothing when there are none.
 *
 * @param props.currentId the set the page is about, or null
 * @return the list, or nothing
 */
export function RecentSets({ currentId }: { currentId: number | null }) {
  const t = useT().common.shell;
  const { data } = useQuery(jobsQuery({ limit: SIDEBAR_RECENT }));
  const items = data?.items ?? [];
  if (!items.length) {
    return null;
  }
  return (
    <section className="recent" aria-labelledby="recent-title">
      <h2 className="sidebar-label" id="recent-title">
        {t.recent}
      </h2>
      <ul>
        {items.slice(0, SIDEBAR_RECENT).map((job) => (
          <li key={job.id}>
            <Link
              className="recent-link"
              to={`/jobs/${job.id}`}
              aria-current={job.id === currentId ? "page" : undefined}
            >
              <span className="recent-name" lang={job.lang ?? undefined}>
                {job.name}
              </span>
              <span className={`recent-status ${job.status}`}>
                <Icon name={STATUS_ICON[job.status]} label={t.recentStatus(job.id, t.recentWords[job.status])} />
              </span>
            </Link>
          </li>
        ))}
      </ul>
    </section>
  );
}
